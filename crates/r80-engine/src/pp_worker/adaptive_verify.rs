// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — #1690 Batch-Adaptive Verify Widths & Multi-Block Staging Ring.

use anyhow::{Context, Result, ensure};
use r80_models::blocks::Drafts;
use r80_models::deepseek_v41::PP_ASYNC_MAX_TOKENS;

use super::copies::TextSoFar;
use super::draft_cut::Checking;
use super::wire::{
    PpWireFrame, STEP_MODE_STANDARD, STEP_MODE_VERIFY6_DSPARK, VERIFY_BATCH_BUCKETS,
    VERIFY_GRAPH_KEY_BASE,
};

/// Maximum decode concurrency eligible for DSpark5 PP4 pipelined speculative verify (`C=1..64`).
pub(super) const DSPARK_MAX_CONCURRENCY: usize = 64;

/// `#1690` batch-adaptive draft-width breakpoints `(min_total_batch, draft_k)` of a drafter with
/// 5 words per round (`verify_k = 1 + draft_k`).
const WIDTHS_OF_FIVE: [(usize, usize); 7] =
    [(1, 5), (2, 5), (4, 4), (8, 3), (16, 2), (32, 2), (64, 1)];
/// The same for a drafter with 7 words per round.
const WIDTHS_OF_SEVEN: [(usize, usize); 7] =
    [(1, 7), (2, 7), (4, 5), (8, 4), (16, 3), (32, 2), (64, 1)];

/// Resolves the active speculative draft width `k_draft` in `1..=widest` for a drafter that makes
/// `widest` words per round:
/// - Track A (`spec_dynamic == false`, `--no-spec-dynamic`): exact Fixed-K (`widest`).
/// - Track B (`spec_dynamic == true`): `#1690` breakpoints by batch size.
#[inline]
pub(super) fn resolve_draft_width(total_batch: usize, widest: usize, spec_dynamic: bool) -> usize {
    let widest = widest.max(1);
    if !spec_dynamic {
        return widest;
    }
    let widths = if widest > 5 {
        &WIDTHS_OF_SEVEN
    } else {
        &WIDTHS_OF_FIVE
    };
    let b = total_batch.max(1);
    let mut chosen = widths[0].1;
    for &(min_b, width) in widths {
        if b >= min_b {
            chosen = width;
        } else {
            break;
        }
    }
    chosen.clamp(1, widest)
}

/// Resolves the target verify query length `verify_k = 1 + draft_width` (`2..=1 + widest`).
#[inline]
pub(super) fn resolve_verify_k(total_batch: usize, widest: usize, spec_dynamic: bool) -> usize {
    resolve_draft_width(total_batch, widest, spec_dynamic) + 1
}

/// How many words per sequence to draft behind a round that checked `verify_k` of each of `sequences`.
/// If the drafter `says_certainty`, rounds are cut by it. Such a cut is about the drafts of that round
/// only: no later round can check more words than were drafted, so the drafter keeps to the usual width.
pub(super) fn drafts_behind(
    verify_k: usize,
    sequences: usize,
    widest: usize,
    says_certainty: bool,
) -> usize {
    let checked = verify_k.saturating_sub(1).max(1);
    if says_certainty {
        checked.max(resolve_draft_width(sequences, widest, true))
    } else {
        checked
    }
}

/// Returns all `(verify_batch, verify_k)` CUDA Graph shapes to capture across PP stages, widest
/// first, for a model that checks up to `rows` words per sequence. Covers `C=1..64` with
/// micro-batch sizes `1, 2, 4, 8, 16` for both Track A Fixed-K (`verify_k = rows`) and Track B 2D
/// dynamic widths. In front of them one or two sequences with rounds of `wide` rows each, for copied
/// drafts, if that is no more than `most` words in all or one sequence alone.
pub(super) fn verify_capture_shapes(
    rows: usize,
    wide: &[usize],
    most: usize,
    spec_dynamic: bool,
) -> Vec<(usize, usize)> {
    let mut shapes = Vec::new();
    if spec_dynamic {
        let both = [1, 2]
            .iter()
            .flat_map(|&b| wide.iter().map(move |&w| (b, w)));
        shapes.extend(both.filter(|&(b, w)| b == 1 || b * w <= most));
        shapes.sort_by_key(|&(b, w)| std::cmp::Reverse((b * w, w)));
    }
    shapes.extend(VERIFY_BATCH_BUCKETS.iter().map(|&b| (b, rows)));
    if spec_dynamic {
        // The narrowest and widest shape per batch size; pipelining halves or quarters a batch.
        let ranges = if rows > 6 {
            [
                (1, 2..rows),
                (2, 4..rows),
                (4, 4..rows),
                (8, 3..6),
                (16, 2..5),
            ]
        } else {
            [(1, 3..6), (2, 3..6), (4, 3..6), (8, 3..5), (16, 2..4)]
        };
        for (batch, widths) in ranges {
            shapes.extend(widths.rev().map(|k| (batch, k)));
        }
    }
    shapes
}

/// Deterministic `GraphCache` key for `(verify_batch, verify_k)` verify CUDA Graphs.
#[inline]
pub(super) const fn verify_graph_key(vb: usize, verify_k: usize) -> u64 {
    VERIFY_GRAPH_KEY_BASE + ((verify_k as u64) * 1024) + (vb as u64)
}

/// Bit flag identifying Stage 0's pre-Engram CUDA Graph (`embed + Layer 0`), which runs while
/// CPU overlaps Layer-1 Engram peer fetch before launching the main `[Layer 1..end]` graph.
pub(super) const ENGRAM_PRE_GRAPH_FLAG: u64 = 1u64 << 62;

#[inline]
pub(super) const fn engram_pre_graph_key(main_key: u64) -> u64 {
    main_key | ENGRAM_PRE_GRAPH_FLAG
}

/// Shared deterministic resolver used by BOTH the non-blocking IB receiver queue and TP rank
/// workers so both sides agree 100% on `(graph_key, xfer_tokens, is_async_ring)`.
pub(super) fn resolve_step_graph_and_xfer<FD, FV>(
    frame: &PpWireFrame,
    has_decode: FD,
    has_verify: FV,
) -> (Option<(u64, usize)>, i32, bool)
where
    FD: Fn(usize) -> bool,
    FV: Fn(usize, usize) -> bool,
{
    let step = &frame.step;
    if frame.mode == STEP_MODE_VERIFY6_DSPARK {
        let verify_k = step.input.max_q_len.max(1) as usize;
        if let Some(vb) = step.graph_bucket
            && has_verify(vb, verify_k)
        {
            let xfer = (vb * verify_k) as i32;
            let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
            return (Some((verify_graph_key(vb, verify_k), vb)), xfer, is_async);
        }
        let xfer = step.input.num_tokens;
        let is_async = xfer > 0 && (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
        return (None, xfer, is_async);
    }

    if frame.mode == STEP_MODE_STANDARD
        && let Some(b) = step.graph_bucket
        && has_decode(b)
    {
        let xfer = b as i32;
        let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
        return (Some((b as u64, b)), xfer, is_async);
    }
    let xfer = step.input.num_tokens;
    let is_async = xfer > 0 && (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
    (None, xfer, is_async)
}

#[derive(Debug, Clone)]
pub(super) struct PrefetchedVerifyResult {
    pub(super) expected_pos: i32,
    pub(super) expected_tok: i32,
    pub(super) accepted_tokens: Vec<i32>,
    /// Drafts that the round checked.
    pub(super) checked: usize,
    pub(super) new_drafts: Option<Drafts>,
}

#[derive(Debug, Default, Clone)]
pub(super) struct SpecSlotState {
    /// Next drafted tokens `[d1..]` anchored at `(expected_anchor_pos, expected_anchor_tok)`.
    pub(super) pending_drafts: Option<(i32, i32, Drafts)>,
    /// What the round under way checks, for `DraftCut`.
    pub(super) checking: Checking,
    /// All words up to the anchor of the next round, to copy drafts from.
    pub(super) text: Option<TextSoFar>,
    /// Live `(logical_blk, phys_staging_blk)` mappings holding speculative KV for logical blocks
    /// crossed ahead of scheduler allocation (up to `staging_per_slot` concurrent blocks).
    pub(super) staged_blocks: Vec<(usize, i32)>,
    pub(super) staging_parity: usize,
    /// Cached verified output when a speculatively pre-launched PP micro-batch was drained
    /// ahead of a prefill / batch-shape transition.
    pub(super) prefetched_result: Option<PrefetchedVerifyResult>,
}

impl SpecSlotState {
    pub(super) fn clear(&mut self) {
        self.pending_drafts = None;
        self.text = None;
        self.staged_blocks.clear();
        self.prefetched_result = None;
    }

    #[inline]
    pub(super) fn staged_block_for(&self, lblk: usize) -> Option<i32> {
        self.staged_blocks
            .iter()
            .find(|&&(l, _)| l == lblk)
            .map(|&(_, sblk)| sblk)
    }

    #[inline]
    pub(super) fn free_staging_blocks(&self, cap: usize) -> usize {
        cap.saturating_sub(self.staged_blocks.len())
    }

    /// Allocates an unused physical staging block from `[staging_base + slot * cap .. + cap]`
    /// without evicting still-live staged logical blocks. Under `dcp_size > 1`, prefers a candidate
    /// whose DCP shard matches `lblk % dcp_size` so later `sblk -> real_blk` copies stay local.
    pub(super) fn allocate_staging_block(
        &mut self,
        staging_base: i32,
        slot: i32,
        cap: usize,
        lblk: usize,
        dcp_size: usize,
    ) -> Option<i32> {
        if let Some(existing) = self.staged_block_for(lblk) {
            return Some(existing);
        }
        if cap == 0 || self.staged_blocks.len() >= cap {
            return None;
        }
        let base = staging_base + slot * (cap as i32);
        let dcp = dcp_size.max(1);
        if dcp > 1 {
            let want_shard = lblk % dcp;
            for off in 0..cap {
                let idx = (self.staging_parity + off) % cap;
                let cand = base + (idx as i32);
                if (cand as usize) % dcp == want_shard
                    && !self.staged_blocks.iter().any(|&(_, sb)| sb == cand)
                {
                    self.staging_parity = (idx + 1) % cap;
                    self.staged_blocks.push((lblk, cand));
                    return Some(cand);
                }
            }
        }
        for off in 0..cap {
            let idx = (self.staging_parity + off) % cap;
            let cand = base + (idx as i32);
            if !self.staged_blocks.iter().any(|&(_, sb)| sb == cand) {
                self.staging_parity = (idx + 1) % cap;
                self.staged_blocks.push((lblk, cand));
                return Some(cand);
            }
        }
        None
    }

    /// Drops staged entries for logical blocks beyond `last_accepted_pos` (never committed).
    pub(super) fn prune_unreached(&mut self, last_accepted_pos: usize, block_size: usize) {
        let bs = block_size.max(1);
        self.staged_blocks
            .retain(|&(lblk, _)| last_accepted_pos >= lblk * bs);
    }

    /// Emits GPU KV block copies (`sblk -> real_blk`) for every staged logical block that now has
    /// a real physical block in `known_blocks`, immediately releasing the staging block.
    pub(super) fn drain_ready_copies(
        &mut self,
        known_blocks: &[i32],
        src_out: &mut Vec<i32>,
        dst_out: &mut Vec<i32>,
    ) {
        self.staged_blocks.retain(|&(lblk, sblk)| {
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                let real_blk = known_blocks[lblk];
                if real_blk != sblk {
                    src_out.push(sblk);
                    dst_out.push(real_blk);
                }
                false
            } else {
                true
            }
        });
    }

    /// Fills `row` with the blocks of a round, whose first word is in block `first` and whose last one is
    /// in the last block. A round reads the blocks before its own words too. Where rows still lie in a
    /// staging block, that one counts, and not the one of `known` that they are copied to later: a wide
    /// round may have left whole blocks behind it that the scheduler has not seen, or has only just given.
    /// Blocks for new rows come from `take`.
    pub(super) fn fill_row(
        &mut self,
        row: &mut [i32],
        known: &[i32],
        first: usize,
        mut take: impl FnMut(&mut Self, usize) -> Option<i32>,
    ) -> Result<()> {
        let given = known.len().min(row.len());
        row[..given].copy_from_slice(&known[..given]);
        row[given..].fill(-1);
        for &(lblk, sblk) in &self.staged_blocks {
            if let Some(block) = row.get_mut(lblk) {
                *block = sblk;
            }
        }
        for (lblk, block) in row.iter_mut().enumerate().skip(first.min(given)) {
            if *block < 0 {
                ensure!(
                    lblk >= first,
                    "no block has the rows of logical block {lblk}"
                );
                *block = take(self, lblk)
                    .with_context(|| format!("no staging block left for logical block {lblk}"))?;
            }
        }
        Ok(())
    }

    /// Returns `true` when enough free staging blocks exist to prelaunch `[next_pos .. next_pos + draft_k]`
    /// across any 16-token KV block boundary without stalling the PP4 pipeline, and when all rows before
    /// them are somewhere.
    pub(super) fn can_prelaunch_blocks(
        &self,
        next_pos: usize,
        draft_k: usize,
        block_size: usize,
        cap: usize,
        known_blocks: &[i32],
    ) -> bool {
        let bs = block_size.max(1);
        let start_lblk = next_pos / bs;
        let end_lblk = (next_pos + draft_k) / bs;
        let mut between = known_blocks.len()..start_lblk;
        if between.any(|lblk| self.staged_block_for(lblk).is_none()) {
            return false;
        }
        let mut needed = 0usize;
        for lblk in start_lblk..=end_lblk {
            if self.staged_block_for(lblk).is_some() {
                continue;
            }
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                continue;
            }
            needed += 1;
        }
        self.free_staging_blocks(cap) >= needed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: usize = 16;
    const CAP: usize = 8;

    /// Without certainty the drafter follows the round before it. With it, a cut round of 3 rows still brings all the
    /// drafts that the next one may check.
    #[test]
    fn a_cut_round_does_not_shorten_the_drafts_of_the_next_one() {
        for verify_k in 3..=6 {
            assert_eq!(drafts_behind(verify_k, 1, 5, false), verify_k - 1);
            assert_eq!(drafts_behind(verify_k, 1, 5, true), 5);
            assert_eq!(drafts_behind(verify_k, 4, 5, true), (verify_k - 1).max(4));
        }
        for sequences in 1..=DSPARK_MAX_CONCURRENCY {
            let width = resolve_draft_width(sequences, 5, true);
            assert_eq!(drafts_behind(3, sequences, 5, true), width.max(2));
        }
    }

    /// The blocks of a round of `rows` words from position `first` on. Staging blocks start at 1000.
    fn row(
        state: &mut SpecSlotState,
        known: &[i32],
        first: usize,
        rows: usize,
    ) -> Result<Vec<i32>> {
        let mut row = vec![-7; (first + rows - 1) / BLOCK + 1];
        state.fill_row(&mut row, known, first / BLOCK, |state, lblk| {
            state.allocate_staging_block(1000, 0, CAP, lblk, 1)
        })?;
        Ok(row)
    }

    #[test]
    fn a_round_behind_a_wide_one_reads_every_block_before_it() -> Result<()> {
        let mut state = SpecSlotState::default();
        // The scheduler knows block 0. 32 words from position 14 on go to two more, and all of them hold.
        assert_eq!(row(&mut state, &[10], 14, 32)?, [10, 1000, 1001]);
        state.prune_unreached(45, BLOCK);
        // The next round starts in block 2, and only a staging block has the rows of block 1.
        assert!(state.can_prelaunch_blocks(46, 7, BLOCK, CAP, &[10]));
        assert_eq!(row(&mut state, &[10], 46, 8)?, [10, 1000, 1001, 1002]);
        Ok(())
    }

    #[test]
    fn rows_count_where_they_lie_until_they_are_copied() -> Result<()> {
        let mut state = SpecSlotState::default();
        assert_eq!(row(&mut state, &[10], 15, 16)?, [10, 1000]);
        assert_eq!(row(&mut state, &[10], 31, 16)?, [10, 1000, 1001]);
        // The scheduler gives block 1 while the second round is under way, and a third one follows at once.
        let known = [10, 11];
        assert_eq!(row(&mut state, &known, 47, 8)?, [10, 1000, 1001, 1002]);
        // From the frame on that has the copy, the scheduler's block counts.
        let (mut from, mut to) = (Vec::new(), Vec::new());
        state.drain_ready_copies(&known, &mut from, &mut to);
        assert_eq!((from, to), (vec![1000], vec![11]));
        assert_eq!(row(&mut state, &known, 47, 8)?, [10, 11, 1001, 1002]);
        Ok(())
    }

    #[test]
    fn no_round_starts_behind_rows_that_are_nowhere() {
        let mut state = SpecSlotState::default();
        assert!(!state.can_prelaunch_blocks(46, 7, BLOCK, CAP, &[10]));
        assert!(row(&mut state, &[10], 46, 8).is_err());
        assert!(state.can_prelaunch_blocks(30, 7, BLOCK, CAP, &[10]));
    }

    #[test]
    fn staging_blocks_run_out_with_an_error() {
        let mut state = SpecSlotState::default();
        assert!(!state.can_prelaunch_blocks(16, CAP * BLOCK, BLOCK, CAP, &[10]));
        assert!(row(&mut state, &[10], 16, CAP * BLOCK).is_ok());
        assert!(row(&mut state, &[10], 16, CAP * BLOCK + 1).is_err());
    }
}
