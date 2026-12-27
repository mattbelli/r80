// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 working memory: the residual stream, the token picks and one scratch block
// that attention, experts and pictures take turns to use.

use anyhow::Result;
use r80_ops::mla_sparse::{
    attn_mla_sparse_int4_max_heads, attn_mla_sparse_int4_workspace_bytes,
};
use r80_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::Dims;
use super::attention::longest_list;
use super::shape::ROW;
use super::side::SHORT_ROWS;

const MIB: usize = 1024 * 1024;
/// More rows of experts than fit run in chunks.
const EXPERT_SCRATCH_CAP: usize = 384 * MIB;
const SCORE_BYTES: usize = 64 * MIB;

/// A piece of the scratch block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Part {
    pub(super) at: usize,
    pub(super) len: usize,
}

/// Lays pieces out one after the other.
#[derive(Default)]
struct Layout {
    used: usize,
}

impl Layout {
    fn part(&mut self, len: usize) -> Part {
        let at = self.used;
        self.used = (at + len).next_multiple_of(256);
        Part { at, len }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct AttentionParts {
    pub(super) kv: Part,          // [tokens, 576] FP16
    pub(super) q_low: Part,       // [tokens, q_lora] FP16
    pub(super) q_low_norm: Part,  // [tokens, q_lora] FP16
    pub(super) q_folded: Part,    // [tokens, heads, 576] FP16
    pub(super) latent: Part,      // [tokens, heads, 512] FP16
    pub(super) group_q: Part,     // [tokens, heads at once, 576] FP16: queries of a group of heads
    pub(super) group_out: Part,   // [tokens, heads at once, 512] FP16
    pub(super) sparse: Part,      // workspace of the attention kernel
    pub(super) index_key: Part,   // [tokens, 128] FP16
    pub(super) index_heads: Part, // [tokens, 32] FP16
    pub(super) index_q: Part,     // [tokens, 32, 128] FP16
    pub(super) index_q8: Part,    // [tokens, 32, 128] INT8, rotated
    pub(super) index_w: Part,     // [tokens, 32] FP32, times the scales of index_q8
    pub(super) scores: Part,      // [rows, context] FP16
    /// What lasts from the search of a pass until it reads the rows. The second half of a step has its own, as it
    /// searches before the first one has read.
    pub(super) heads: [Part; 2], // [tokens, heads, 256] FP16: queries, later values
    pub(super) picks: [Part; 2],  // [tokens, index_topk] INT32: positions the last search chose
}

#[derive(Debug, Clone, Copy)]
pub(super) struct FfnParts {
    pub(super) mid: Part,     // [tokens, width] FP16
    pub(super) logits: Part,  // [tokens, experts] FP32
    pub(super) ids: Part,     // [tokens, top_k] INT32
    pub(super) weights: Part, // [tokens, top_k] FP32
    pub(super) shared: Part,  // [tokens, hidden] FP32: the shared expert of a short step
    pub(super) work: Part,    // the experts' workspace
}

/// What the layers of this stage need at most.
#[derive(Debug, Clone, Copy)]
pub(super) struct Widest {
    /// Rows of a step.
    pub(super) tokens: usize,
    /// Rows that run in one piece: all of them, or half of a prompt chunk.
    pub(super) piece: usize,
    pub(super) heads: usize,
    pub(super) ffn: usize,
    /// Bytes of scratch for the routed experts of a piece.
    pub(super) expert_scratch: usize,
    /// Bytes of scratch that the picture part borrows.
    pub(super) pictures: usize,
}

/// Rows of a buffer with the picks of up to `tokens` tokens. An exchange between cards may give each of them a share as
/// long as the first one.
pub(super) fn pick_rows(tokens: usize) -> usize {
    tokens + 3
}

/// `at_once` heads fit into one launch of the attention, which needs `sparse_bytes`.
fn attention_parts(
    d: &Dims,
    w: &Widest,
    (at_once, sparse_bytes): (usize, usize),
) -> (AttentionParts, usize) {
    let (mut l, t) = (Layout::default(), w.piece);
    let index_dim = d.index_heads * d.index_dim;
    let group = if w.heads > at_once { at_once } else { 0 };
    // The same place for both halves where a step runs in one piece.
    let halves = if t < w.tokens { 2 } else { 1 };
    let each = |l: &mut Layout, len: usize| {
        let first = l.part(len);
        [first, if halves == 2 { l.part(len) } else { first }]
    };
    let heads = each(&mut l, t * w.heads * (d.key + d.rope).max(d.value) * 2);
    let picks = each(&mut l, pick_rows(t) * d.index_topk * 4);
    let parts = AttentionParts {
        kv: l.part(t * ROW * 2),
        q_low: l.part(t * d.q_lora * 2),
        q_low_norm: l.part(t * d.q_lora * 2),
        q_folded: l.part(t * w.heads * ROW * 2),
        latent: l.part(t * w.heads * d.latent * 2),
        group_q: l.part(t * group * ROW * 2),
        group_out: l.part(t * group * d.latent * 2),
        sparse: l.part(sparse_bytes),
        index_key: l.part(t * d.index_dim * 2),
        index_heads: l.part(t * d.index_heads * 2),
        index_q: l.part(t * index_dim * 2),
        index_q8: l.part(t * index_dim),
        index_w: l.part(t * d.index_heads * 4),
        scores: l.part(SCORE_BYTES.max(d.max_context.next_multiple_of(64) * 2)),
        heads,
        picks,
    };
    (parts, l.used)
}

fn ffn_parts(d: &Dims, w: &Widest, expert_bytes: usize) -> (FfnParts, usize) {
    let (mut l, t) = (Layout::default(), w.piece);
    let parts = FfnParts {
        mid: l.part(t * w.ffn * 2),
        logits: l.part(t * d.experts * 4),
        ids: l.part(t * d.top_k * 4),
        weights: l.part(t * d.top_k * 4),
        shared: l.part(t.min(SHORT_ROWS) * d.hidden * 4),
        work: l.part(expert_bytes),
    };
    (parts, l.used)
}

/// The rows of the context that every token of a step reads.
pub(super) struct RowLists {
    rows: DeviceBuffer,   // [tokens, entries] INT32
    counts: DeviceBuffer, // [tokens, 4] INT32
}

impl RowLists {
    /// The lists of `stride` entries each from token `first` of the step on.
    pub(super) fn rows_of(&self, first: usize, stride: usize) -> *mut i32 {
        DeviceMutPtr::from_buf_offset(&self.rows, first * stride * 4).as_typed_mut_ptr::<i32>()
    }

    pub(super) fn counts_of(&self, first: usize) -> *mut i32 {
        DeviceMutPtr::from_buf_offset(&self.counts, first * 16).as_typed_mut_ptr::<i32>()
    }
}

pub(super) struct Buffers {
    pub(super) residual: DeviceBuffer, // [tokens, hidden] FP16
    /// The normed input of attention. The feed-forward block leaves its output here.
    pub(super) attn_in: DeviceBuffer, // [tokens, hidden] FP16
    /// The normed input of the feed-forward block. Attention leaves its output here.
    pub(super) ffn_in: DeviceBuffer, // [tokens, hidden] FP16
    pub(super) cycle_input: DeviceBuffer, // [tokens, hidden] FP16
    pub(super) angles: DeviceBuffer,   // [tokens, 32, 2] FP32
    pub(super) inv_freq: DeviceBuffer, // [32] FP32
    /// One per search whose picks are needed later, the first one for all others.
    pub(super) lists: Vec<RowLists>,
    /// 0, 1, 2, ...: the picks of every token while the context is no longer than the list.
    pub(super) all_positions: DeviceBuffer, // [index_topk] INT32
    pub(super) owned_blocks: DeviceBuffer, // [batch, blocks] INT32
    pub(super) owned_counts: DeviceBuffer, // [batch] INT32
    /// The most rows that fit the scratch block: a step in one piece, or half of it.
    pub(super) piece_rows: usize,
    /// Heads that one launch of the attention takes. Only a model on a single card has more.
    pub(super) heads_at_once: usize,
    pub(super) attention: AttentionParts,
    pub(super) ffn: FfnParts,
    scratch: DeviceBuffer,
}

/// The angle every rotary pair turns per position, in FP32 like the reference implementation.
pub(super) fn inverse_frequencies(theta: f32, pairs: usize) -> Vec<f32> {
    (0..pairs)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / (2 * pairs) as f32))
        .collect()
}

impl Buffers {
    pub(super) fn new(
        sess: &Session,
        d: &Dims,
        w: &Widest,
        pick_lists: usize,
        has_loop: bool,
        blocks_per_seq: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let hidden = w.tokens * d.hidden * 2;
        let heads_at_once = attn_mla_sparse_int4_max_heads().max(1) as usize;
        let entries = longest_list(d.index_topk, has_loop);
        let sparse = attn_mla_sparse_int4_workspace_bytes(
            w.piece as i32,
            w.heads.min(heads_at_once) as i32,
            entries as i32,
        )?;
        let (attention, attention_bytes) = attention_parts(d, w, (heads_at_once, sparse));
        let (ffn, ffn_bytes) = ffn_parts(d, w, w.expert_scratch.min(EXPERT_SCRATCH_CAP));
        let inv_freq = sess.alloc_buffer(d.rope / 2 * 4)?;
        inv_freq.copy_from_host_slice(&inverse_frequencies(d.rope_theta, d.rope / 2), stream)?;
        let all_positions = sess.alloc_buffer(d.index_topk * 4)?;
        let positions: Vec<i32> = (0..d.index_topk as i32).collect();
        all_positions.copy_from_host_slice(&positions, stream)?;
        r80_ops::mem::stream_sync(stream)?;
        Ok(Self {
            residual: sess.alloc_zeroed(hidden, stream)?,
            attn_in: sess.alloc_zeroed(hidden, stream)?,
            ffn_in: sess.alloc_zeroed(hidden, stream)?,
            cycle_input: sess.alloc_buffer(if has_loop { hidden } else { 0 })?,
            angles: sess.alloc_buffer(w.tokens * d.rope * 4)?,
            inv_freq,
            lists: (0..pick_lists)
                .map(|_| {
                    anyhow::Ok(RowLists {
                        rows: sess.alloc_buffer(w.tokens * entries * 4)?,
                        counts: sess.alloc_buffer(w.tokens * 16)?,
                    })
                })
                .collect::<Result<_>>()?,
            all_positions,
            owned_blocks: sess.alloc_buffer(d.max_batch * blocks_per_seq * 4)?,
            owned_counts: sess.alloc_buffer(d.max_batch * 4)?,
            piece_rows: w.piece,
            heads_at_once,
            attention,
            ffn,
            scratch: sess.alloc_buffer(attention_bytes.max(ffn_bytes).max(w.pictures))?,
        })
    }

    #[inline]
    pub(super) fn at(&self, part: Part) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.scratch, part.at)
    }

    #[inline]
    pub(super) fn read(&self, part: Part) -> DevicePtr {
        self.at(part).into()
    }

    pub(super) fn scratch(&self) -> &DeviceBuffer {
        &self.scratch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angles_per_position_match_the_reference() {
        // torch: 1.0 / (8e6 ** (torch.arange(0, 64, 2, dtype=torch.int64).float() / 64))
        let want: [u32; 32] = [
            0x3f800000, 0x3f1bc84c, 0x3ebd9851, 0x3e66bf20, 0x3e0c6a42, 0x3daae464, 0x3d4ffbfc,
            0x3cfd2099, 0x3c9a08c8, 0x3c3b77ab, 0x3be42844, 0x3b8ad6e3, 0x3b28f979, 0x3acda683,
            0x3a7a4971, 0x3a184e4a, 0x39b95d21, 0x396198d6, 0x3909480c, 0x38a71410, 0x384b57bd,
            0x37f77a71, 0x379698c3, 0x373748a4, 0x36df10c4, 0x3687bdae, 0x3625341a, 0x35c90f9a,
            0x3574b383, 0x3514e825, 0x34b53a20, 0x345c8ff9,
        ];
        for (i, (got, want)) in inverse_frequencies(8.0e6, 32).iter().zip(want).enumerate() {
            let ulps = got.to_bits().abs_diff(want);
            assert!(ulps == 0, "pair {i}: {ulps} steps off");
        }
    }

    #[test]
    fn scratch_parts_do_not_overlap() {
        let d = Dims::glm54_for_tests();
        let widest = |piece: usize| Widest {
            tokens: 2048,
            piece,
            heads: 32,
            ffn: 6912,
            expert_scratch: 0,
            pictures: 0,
        };
        for piece in [2048, 1024] {
            let (a, used) = attention_parts(&d, &widest(piece), (32, 12345));
            let mut parts = vec![
                a.kv,
                a.q_low,
                a.q_low_norm,
                a.q_folded,
                a.latent,
                a.sparse,
                a.index_key,
                a.index_heads,
                a.index_q,
                a.index_q8,
                a.index_w,
                a.scores,
                a.heads[0],
                a.picks[0],
            ];
            if piece < 2048 {
                parts.extend([a.heads[1], a.picks[1]]);
            } else {
                assert_eq!((a.heads[0], a.picks[0]), (a.heads[1], a.picks[1]));
            }
            parts.sort_by_key(|p| p.at);
            assert!(parts.windows(2).all(|p| p[0].at + p[0].len <= p[1].at));
            assert!(parts.iter().all(|p| p.at.is_multiple_of(256)) && used < 500 * MIB);
        }
        let w = widest(2048);
        let (f, used) = ffn_parts(&d, &w, 1000);
        assert!(f.mid.len == 2048 * 6912 * 2 && f.work.at + 1024 == used);
    }
}
