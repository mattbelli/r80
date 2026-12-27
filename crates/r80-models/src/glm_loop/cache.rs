// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — What GLM-5.4 remembers of the context: a bank of 4-bit rows per layer, index keys, and where
// each sequence ends.
//
// A bank counts all its rows from 0 on, so that a list of numbers says what a token reads:
//   pages   [blocks + 1, block_size]           the coarse halves of all rows, good for 4 bits by themselves
//   fine    [active slots, EXACT + a ring]     the fine halves of the first positions and of the last ones, which
//                                              make them rows in 8 bits
//   kept    [snapshots, EXACT + RECENT]        copies of those
//   rings   [active slots, ring_len, 2]        only in the loop: the later cycle's last rows, in 8 bits as pairs
//   kept    [snapshots, window, 2]             only in the loop: copies of their ends
// If the card has no room for all pages, the last ones follow far behind, in CPU RAM: see `tiers`.

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use r80_ops::mla_sparse as ops_sparse;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatKvBlockArray, OnecatKvBlockCopyManyDesc,
    OnecatMlaSparseRowCopyDesc, OnecatStream, Session,
};

use crate::blocks::host_slab::{HostTierView, RecordRow};
use crate::blocks::meeting::Seat;

use super::shape::{
    CacheShape, EXACT, Fit, LATENT, Place, RECENT, ROTARY, ROW_ARRAYS, RUNS_PER_SLOT, RowPlan, Run,
    SCALES,
};
use super::tiers::{InRam, RowTiers, TierPlan};

/// The 4-bit rows of a layer.
pub(super) struct RowBank {
    pub(super) latent: DeviceBuffer, // [rows, 256]
    pub(super) rotary: DeviceBuffer, // [rows, 64]
    pub(super) scales: DeviceBuffer, // [rows, 2] FP32
}

impl RowBank {
    fn new(sess: &Session, rows: usize, stream: OnecatStream) -> Result<Self> {
        Ok(Self {
            latent: sess.alloc_zeroed(rows * LATENT, stream)?,
            rotary: sess.alloc_zeroed(rows * ROTARY, stream)?,
            scales: sess.alloc_zeroed(rows * SCALES, stream)?,
        })
    }

    /// Each array with the bytes of its rows.
    pub(super) fn arrays(&self) -> [(&DeviceBuffer, usize); 3] {
        [
            (&self.latent, LATENT),
            (&self.rotary, ROTARY),
            (&self.scales, SCALES),
        ]
    }

    pub(super) fn scales_ptr(&self) -> *const f32 {
        DevicePtr::from_buf(&self.scales).as_typed_ptr::<f32>()
    }

    pub(super) fn scales_mut(&self) -> *mut f32 {
        DeviceMutPtr::from_buf(&self.scales).as_typed_mut_ptr::<f32>()
    }
}

/// The INT8 index keys of a layer that searches.
pub(super) struct KeyBank {
    pub(super) keys: DeviceBuffer,   // [rows, index_dim]
    pub(super) scales: DeviceBuffer, // [rows, 2] FP32
}

pub(super) struct ContextCache {
    pub(super) shape: CacheShape,
    pub(super) plan: RowPlan,
    /// Per layer. Banks of layers outside the loop end where the rings begin.
    pub(super) rows: Vec<RowBank>,
    in_loop: Vec<bool>,
    /// Per layer that searches: [blocks + 1, block_size, 128].
    pub(super) index: Vec<Option<KeyBank>>,
    /// Where some rows are in CPU RAM.
    pub(super) tiers: Option<RowTiers>,
    /// Then per layer in the loop that searches: its picks [CACHED_TOKENS, picks], for later cycles.
    pub(super) kept_picks: Vec<Option<DeviceBuffer>>,
    pub(super) usable_blocks: usize,
    pub(super) snapshots: usize,
    /// The position behind the last token, per active slot and per kept one.
    slot_end: Vec<usize>,
    kept_end: Vec<usize>,
    /// The same for slots that went to CPU RAM.
    host_end: Vec<usize>,
    runs: DeviceBuffer,
    /// What `copy_blocks` tells the card: all arrays with a record per block, and blocks to copy.
    block_arrays: DeviceBuffer, // [arrays] OnecatKvBlockArray
    block_pairs: DeviceBuffer, // [2, pairs]
}

/// Which layers of a stage search the index and which run in the loop.
#[derive(Debug, Clone, Copy)]
pub(super) struct LayerKinds<'a> {
    pub(super) searches: &'a [bool],
    pub(super) in_loop: &'a [bool],
}

/// The rows of all layers, `rows` on the card for each. With a `seat` all cards of a stage call this together, and those
/// in CPU RAM are there once.
fn banks(
    sess: &Session,
    rows: &[usize],
    tiers: Option<&RowTiers>,
    seat: Option<&Seat>,
    stream: OnecatStream,
) -> Result<Vec<RowBank>> {
    let Some(tiers) = tiers else {
        let banks = rows.iter().map(|&rows| RowBank::new(sess, rows, stream));
        return banks.collect();
    };
    // The first card's rows are there before the others ask for them.
    let of_first: Option<Vec<InRam>> = match seat {
        Some(seat) if seat.card() > 0 => seat.meet(Vec::new())?.into_iter().next(),
        _ => None,
    };
    if let Some(first) = &of_first {
        ensure!(
            first.len() == rows.len(),
            "the first card has rows of {} layers in CPU RAM, this one wants {}",
            first.len(),
            rows.len()
        );
    }
    let banks = rows.iter().enumerate().map(|(layer, &rows)| {
        let of_first = of_first.as_ref().map(|layers| layers[layer]);
        tiers.bank(sess, layer, rows, of_first, stream)
    });
    let banks = banks.collect::<Result<Vec<_>>>()?;
    if let Some(seat) = seat {
        if seat.card() == 0 {
            let in_ram: Vec<InRam> = banks.iter().map(|bank| tiers.in_ram(bank)).collect();
            seat.meet(in_ram)?;
        }
        // Nobody gives rows up that others still have to find.
        seat.meet(())?;
    }
    Ok(banks)
}

impl ContextCache {
    /// With a `seat` all cards of a stage call this together, with the same `fit`.
    pub(super) fn new(
        sess: &Session,
        shape: CacheShape,
        kinds: LayerKinds<'_>,
        fit: Fit,
        ram_granule: Option<usize>,
        seat: Option<&Seat>,
        stream: OnecatStream,
    ) -> Result<Self> {
        let (snapshots, all_rows) = (fit.snapshots, (fit.blocks + 1) * shape.block_size);
        let (plan, tiers) = match ram_granule.filter(|_| fit.on_card < fit.blocks) {
            None => (shape.rows(fit.blocks + 1, snapshots), None),
            Some(granule) => {
                let plan = shape.rows(fit.on_card, snapshots);
                let tiers = TierPlan::new(granule, plan.end, plan.fine, all_rows - plan.fine)?;
                (plan, Some(tiers))
            }
        };
        let last_row = tiers.map_or(plan.end, |t| t.ram + t.ram_rows);
        ensure!(
            i32::try_from(last_row).is_ok(),
            "{last_row} rows of context are more than the lists can name"
        );
        let tiers = tiers
            .map(|plan| RowTiers::new(sess, plan, shape.block_size, kinds.searches, stream))
            .transpose()?;
        let on_card = kinds.in_loop.iter();
        let on_card = on_card.map(|&looped| if looped { plan.end } else { plan.ring });
        let on_card: Vec<usize> = on_card.collect();
        let rows = banks(sess, &on_card, tiers.as_ref(), seat, stream)?;
        let keys = |own: bool| -> Result<Option<KeyBank>> {
            if !own {
                return Ok(None);
            }
            Ok(Some(KeyBank {
                keys: sess.alloc_zeroed(all_rows * shape.index_dim, stream)?,
                scales: sess.alloc_zeroed(all_rows * SCALES, stream)?,
            }))
        };
        let kept_picks = |(&own, &looped): (&bool, &bool)| -> Result<Option<DeviceBuffer>> {
            if !(own && looped && tiers.is_some()) {
                return Ok(None);
            }
            Ok(Some(sess.alloc_buffer(shape.kept_picks_bytes())?))
        };
        let arrays = ROW_ARRAYS.len() * shape.layers + 2 * shape.index_layers;
        let cache = Self {
            shape,
            plan,
            rows,
            in_loop: kinds.in_loop.to_vec(),
            index: kinds
                .searches
                .iter()
                .map(|&own| keys(own))
                .collect::<Result<_>>()?,
            kept_picks: kinds
                .searches
                .iter()
                .zip(kinds.in_loop)
                .map(kept_picks)
                .collect::<Result<_>>()?,
            tiers,
            usable_blocks: fit.blocks,
            snapshots,
            slot_end: vec![0; shape.slots()],
            kept_end: vec![0; snapshots],
            host_end: Vec::new(),
            runs: sess.alloc_buffer((shape.slots() + snapshots) * RUNS_PER_SLOT * 12)?,
            block_arrays: sess.alloc_buffer(arrays * size_of::<OnecatKvBlockArray>())?,
            block_pairs: sess.alloc_buffer(2 * 4 * (shape.max_batch * 2).max(16))?,
        };
        cache
            .block_arrays
            .copy_from_host_slice(&cache.block_arrays(), stream)?;
        Ok(cache)
    }

    fn block_arrays(&self) -> Vec<OnecatKvBlockArray> {
        let rows = self.host_tier_view(Vec::new()).blocks;
        rows.iter()
            .map(|row| {
                let (from, bytes) = row.jump.unwrap_or((i32::MAX as usize, 0));
                OnecatKvBlockArray {
                    base: row.memory.as_mut_ptr(),
                    jump_bytes: bytes as i64,
                    bytes_per_block: row.record_bytes as i32,
                    jump_from: from as i32,
                }
            })
            .collect()
    }

    /// Blocks whose rows are on the card: the first ones.
    pub(super) fn blocks_on_card(&self) -> usize {
        let tiers = self.tiers.as_ref();
        tiers.map_or(self.usable_blocks, |t| {
            t.plan.card_rows / self.shape.block_size
        })
    }

    /// The block and the slot that padded rows of a captured step write to.
    pub(super) fn dummy_block(&self) -> i32 {
        self.usable_blocks as i32
    }

    pub(super) fn dummy_slot(&self) -> i32 {
        self.shape.max_batch as i32
    }

    pub(super) fn first_snapshot(&self) -> i32 {
        self.dummy_slot() + 1
    }

    /// Notes where the sequences of a step end, so that their slots can be kept afterwards.
    pub(super) fn note_ends(&mut self, slots: &[i32], starts: &[i32], positions: &[i32]) {
        for (&slot, bounds) in slots.iter().zip(starts.windows(2)) {
            let tokens = step_tokens(bounds, positions.len());
            if let (Some(end), Some(&last)) = (
                usize::try_from(slot)
                    .ok()
                    .and_then(|s| self.slot_end.get_mut(s)),
                positions[tokens].last(),
            ) {
                *end = usize::try_from(last + 1).unwrap_or(0);
            }
        }
    }

    /// Copies what belongs to a slot between active ones and kept ones. An active slot's end is the
    /// end of the step at hand, so rows that come back into it do not move that end.
    pub(super) fn copy_slots(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        let (mut saved, mut restored) = (Vec::with_capacity(copies.len()), Vec::new());
        for &(src, dst) in copies {
            let place = |slot| self.shape.place(slot, self.snapshots);
            match (place(src), place(dst)) {
                (Some(from @ Place::Active(slot)), Some(to @ Place::Kept(kept))) => {
                    self.kept_end[kept] = self.slot_end[slot];
                    saved.push(((from, to), self.slot_end[slot]));
                }
                (Some(from @ Place::Kept(kept)), Some(to @ Place::Active(_))) => {
                    restored.push(((from, to), self.kept_end[kept]));
                }
                _ => bail!("cannot copy the rows of slot {src} to slot {dst}"),
            }
        }
        self.copy_rows(&saved, stream)?;
        self.copy_rows(&restored, stream)
    }

    /// Keeps what belongs to an active slot as it was behind token `end`, some words ago: the rings still have the rows
    /// before it.
    pub(super) fn keep_slot(
        &mut self,
        (slot, kept): (i32, i32),
        end: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let place = |slot| self.shape.place(slot, self.snapshots);
        let (Some(from @ Place::Active(active)), Some(to @ Place::Kept(at))) =
            (place(slot), place(kept))
        else {
            bail!("cannot keep the rows of slot {slot} in slot {kept}");
        };
        let last = self.slot_end[active];
        ensure!(
            (1..=last).contains(&end) && last - end <= self.shape.rows_to_spare(),
            "slot {slot} is at token {last}, too far from {end} to keep that"
        );
        self.kept_end[at] = end;
        self.copy_rows(&[((from, to), end)], stream)
    }

    fn copy_rows(&self, slots: &[((Place, Place), usize)], stream: OnecatStream) -> Result<()> {
        // Those of the fine halves come first: layers outside the loop only have these.
        let fine = slots
            .iter()
            .flat_map(|&(places, end)| self.shape.fine_runs(&self.plan, places, end));
        let mut runs: Vec<Run> = fine.collect();
        let of_all_layers = runs.len();
        for &(places, end) in slots {
            runs.extend(self.shape.window_runs(&self.plan, places, end));
        }
        let Some(longest) = runs.iter().map(|r| r.rows).max() else {
            return Ok(());
        };
        let list: Vec<i32> = runs
            .iter()
            .flat_map(|r| [r.source as i32, r.target as i32, r.rows as i32])
            .collect();
        ensure!(list.len() * 4 <= self.runs.len(), "too many slots at once");
        self.runs.copy_from_host_slice(&list, stream)?;
        for (bank, &looped) in self.rows.iter().zip(&self.in_loop) {
            let desc = OnecatMlaSparseRowCopyDesc {
                latent_u4: bank.latent.as_mut_ptr(),
                rotary_u8: bank.rotary.as_mut_ptr(),
                scales_fp32: bank.scales_mut(),
                runs: DevicePtr::from_buf(&self.runs).as_typed_ptr::<i32>(),
                num_runs: if looped { runs.len() } else { of_all_layers } as i32,
                max_rows: longest as i32,
            };
            ops_sparse::attn_mla_sparse_row_copy_int4(&desc, stream)?;
        }
        Ok(())
    }

    /// What a later prompt resumes from: blocks of context, and kept slots with the drafter's
    /// slots `drafter`. Sums give every card the same bits, so all cards hold the same context.
    pub(super) fn host_tier_view(&self, drafter: Vec<RecordRow>) -> HostTierView {
        let (shape, plan, slots) = (&self.shape, &self.plan, self.shape.slots());
        // Records of `rows` rows each from row `first` on, the first with the number `number`.
        let records = |(buffer, bytes): (&DeviceBuffer, usize),
                       (first, rows): (usize, usize),
                       records: usize,
                       number: usize| RecordRow {
            memory: DeviceMutPtr::from_buf_offset(buffer, first * bytes),
            record_bytes: rows * bytes,
            records,
            first: number,
            jump: None,
            common: true,
        };
        let pages = (0, shape.block_size);
        let blocks = |array| records(array, pages, self.usable_blocks + 1, 0);
        // Rows of blocks without room on the card.
        let tiers = self.tiers.as_ref();
        let jump = tiers.map(|t| (self.blocks_on_card(), t.plan.ram - t.plan.card_rows));
        let rows = |(buffer, bytes)| RecordRow {
            jump: jump.map(|(from, rows)| (from, rows * bytes)),
            ..blocks((buffer, bytes))
        };
        let context = self.rows.iter().flat_map(RowBank::arrays);
        let index = self.index.iter().flatten();
        let index = index.flat_map(|b| [(&b.keys, shape.index_dim), (&b.scales, SCALES)]);
        let fine = (plan.kept_fine, EXACT + RECENT);
        let fine = |array| records(array, fine, self.snapshots, slots);
        let window = |array| {
            let rows = (plan.kept, 2 * shape.window);
            records(array, rows, self.snapshots, slots)
        };
        let looped = self.rows.iter().zip(&self.in_loop);
        let looped = looped.filter(|&(_, &looped)| looped).map(|(bank, _)| bank);
        HostTierView {
            blocks: context.clone().map(rows).chain(index.map(blocks)).collect(),
            snapshots: context
                .map(fine)
                .chain(looped.flat_map(RowBank::arrays).map(window))
                .chain(drafter)
                .collect(),
            block_shards: (1, 0),
        }
    }

    /// Slots leave for CPU RAM, then others come back, as `(slot, place in RAM)`: where they end
    /// goes with them.
    pub(super) fn note_host_moves(
        &mut self,
        out: &[(usize, usize)],
        back: &[(usize, usize)],
        blocks_back: bool,
    ) -> Result<()> {
        if blocks_back && let Some(tiers) = &mut self.tiers {
            tiers.forget();
        }
        move_ends(
            self.slot_end.len(),
            &mut self.kept_end,
            &mut self.host_end,
            (out, back),
        )
    }

    /// Copies the rows and keys of whole blocks. No target may be a source.
    pub(super) fn copy_blocks(&self, src: &[i32], dst: &[i32], stream: OnecatStream) -> Result<()> {
        let pairs: Vec<(i32, i32)> = src
            .iter()
            .copied()
            .zip(dst.iter().copied())
            .filter(|&(s, d)| s >= 0 && d >= 0 && s != d)
            .collect();
        let tiers = self.tiers.as_ref().map(RowTiers::whole_cache);
        for chunk in pairs.chunks(self.block_pairs.len() / 8) {
            let (from, to): (Vec<i32>, Vec<i32>) = chunk.iter().copied().unzip();
            let list = [from, to].concat();
            self.block_pairs.copy_from_host_slice(&list, stream)?;
            let blocks = |first: usize| {
                DevicePtr::from_buf_offset(&self.block_pairs, first * 4).as_typed_ptr::<i32>()
            };
            let desc = OnecatKvBlockCopyManyDesc {
                arrays: DevicePtr::from_buf(&self.block_arrays).as_typed_ptr(),
                src_blocks: blocks(0),
                dst_blocks: blocks(chunk.len()),
                num_arrays: (self.block_arrays.len() / size_of::<OnecatKvBlockArray>()) as i32,
                num_pairs: chunk.len() as i32,
                block_size: self.shape.block_size as i32,
                num_groups: self.tiers.as_ref().map_or(0, RowTiers::num_groups),
                ..Default::default()
            };
            ops_sparse::kv_block_copy_many(&desc, tiers.as_ref(), stream)?;
        }
        Ok(())
    }
}

type Moves<'a> = &'a [(usize, usize)];

/// `kept` holds the ends of the slots from `first` on, `host` those in CPU RAM.
fn move_ends(
    first: usize,
    kept: &mut [usize],
    host: &mut Vec<usize>,
    (out, back): (Moves<'_>, Moves<'_>),
) -> Result<()> {
    let at = |slot: usize| slot.checked_sub(first).filter(|&at| at < kept.len());
    let no_slot = |slot: usize| format!("slot {slot} is not a kept one");
    for &(slot, place) in out {
        let end = kept[at(slot).with_context(|| no_slot(slot))?];
        if place >= host.len() {
            host.resize(place + 1, 0);
        }
        host[place] = end;
    }
    let mut returned = Vec::with_capacity(back.len());
    for &(slot, place) in back {
        let end = host.get(place).copied();
        returned.push((
            at(slot).with_context(|| no_slot(slot))?,
            end.with_context(|| format!("no slot was ever kept in place {place} of CPU RAM"))?,
        ));
    }
    for (at, end) in returned {
        kept[at] = end;
    }
    Ok(())
}

/// The tokens of one sequence, cut to what the step really has.
fn step_tokens(bounds: &[i32], len: usize) -> Range<usize> {
    let end = usize::try_from(bounds[1]).unwrap_or(0).min(len);
    usize::try_from(bounds[0]).unwrap_or(0).min(end)..end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kept_slot_takes_its_end_to_ram_and_back() {
        let (mut kept, mut host) = (vec![100, 200, 300], Vec::new());
        // Slot 10 leaves for place 2. Slot 9 leaves, then 10 gets the first one back.
        move_ends(9, &mut kept, &mut host, (&[(10, 2)], &[])).unwrap();
        kept[1] = 777;
        move_ends(9, &mut kept, &mut host, (&[(9, 0)], &[(10, 2), (11, 0)])).unwrap();
        assert_eq!(kept, [100, 200, 100]);
        assert!(move_ends(9, &mut kept, &mut host, (&[(8, 0)], &[])).is_err());
        assert!(move_ends(9, &mut kept, &mut host, (&[(12, 0)], &[])).is_err());
        assert!(move_ends(9, &mut kept, &mut host, (&[], &[(9, 5)])).is_err());
    }

    #[test]
    fn step_bounds_never_leave_the_step() {
        assert_eq!(step_tokens(&[2, 5], 9), 2..5);
        assert_eq!(step_tokens(&[2, 50], 9), 2..9);
        assert_eq!(step_tokens(&[-1, -1], 9), 0..0);
    }
}
