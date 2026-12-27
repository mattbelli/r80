// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 attention: queries, rows of the context and the sparse attention in the latent space.

use std::ptr;

use anyhow::Result;
use r80_ops::mla_sparse as ops_sparse;
use r80_ops::norm_hc as ops_norm;
use r80_ops::tensor as ops_tensor;
use r80_ops::{
    DeviceMutPtr, DevicePtr, Fp8TilesLaunch, OnecatDtype, OnecatHeadLinearDesc,
    OnecatMlaSparseInt4Desc, OnecatMlaSparseRowListDesc, OnecatMlaSparseRowWriteDesc,
    OnecatMlaSparseTiers, OnecatRmsNormDesc, OnecatSliceCopyDesc,
};

use super::buffers::Part;
use super::cache::KeyBank;
use super::forward::Step;
use super::schedule::Pass;
use super::shape::{EXACT, RECENT, ROW};
use super::tiers::RowTiers;
use super::weights::{GlmLayer, IndexWeights};
use super::{GlmLoopRank, dense};
use crate::GraphCaptureDims;

/// Picks are read in groups of this many.
const PICK_GROUP: usize = 128;
/// Rows of its own ring that a token of a later cycle reads, and the entries of a list they take.
pub(super) const WINDOW: usize = 128;
pub(super) const RING_ENTRIES: usize = 2 * WINDOW;
/// Where the side stream writes the rows of a short step.
const ROWS_PLACE: usize = 0;

/// What earlier passes of a step leave for later ones.
#[derive(Debug, Default)]
pub(super) struct Shared {
    /// The map of the context's blocks for the index search.
    pub(super) block_map: bool,
    /// The lists of rows, while every token reads its whole context.
    whole_context: bool,
}

/// How the lists of rows of a step look.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ListShape {
    /// Picks per token.
    picks: usize,
    /// Entries for the rows of the ring, in front.
    ring: usize,
}

impl ListShape {
    /// Picks among the first positions of a sequence and among the last ones take two entries.
    fn stride(self) -> usize {
        self.ring + self.picks + self.picks.min(EXACT + RECENT)
    }
}

/// Entries of the longest list a stage makes.
pub(super) fn longest_list(index_topk: usize, has_loop: bool) -> usize {
    let ring = if has_loop { RING_ENTRIES } else { 0 };
    let picks = index_topk;
    ListShape { picks, ring }.stride()
}

impl GlmLoopRank {
    pub(super) fn block_table(&self) -> *const i32 {
        DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>()
    }

    fn state_slots(&self) -> *const i32 {
        DevicePtr::from_buf(&self.step_io.d_state_slots).as_typed_ptr::<i32>()
    }

    /// While the context is no longer than the list of picks, every token takes all of it.
    pub(super) fn takes_all(&self, step: &Step<'_>) -> bool {
        (1..=self.dims.index_topk as i32).contains(&step.dims.max_kv_len)
    }

    /// Whether a step reads rows in CPU RAM through the cache on the card.
    pub(super) fn reads_through_cache(&self, dims: &GraphCaptureDims) -> bool {
        let (tiers, tokens) = (self.cache.tiers.as_ref(), dims.num_tokens.max(0) as usize);
        tiers.is_some_and(|tiers| tiers.caches(tokens))
    }

    /// The rows in CPU RAM, if this step reads them through the cache on the card.
    fn cached(&self, step: &Step<'_>) -> Option<&RowTiers> {
        self.cache.tiers.as_ref().filter(|_| step.cached)
    }

    fn tiers_of(&self, pass: &Pass, step: &Step<'_>) -> Option<OnecatMlaSparseTiers> {
        let tiers = self.cache.tiers.as_ref()?;
        Some(tiers.describe(pass.layer, step.cached))
    }

    /// Whether a pass makes the lists of rows itself or reads those of an earlier one.
    fn makes_lists(&self, pass: &Pass, step: &Step<'_>, shared: &mut Shared) -> bool {
        if let Some(tiers) = self.cached(step) {
            // Groups of layers take turns to use the cache, so what one finds there is gone when it is its turn again.
            tiers.opens_group(pass.layer)
        } else if self.takes_all(step) {
            !std::mem::replace(&mut shared.whole_context, true)
        } else {
            pass.searches
        }
    }

    /// The lists of rows that a pass reads.
    fn lists_of(&self, pass: &Pass, step: &Step<'_>) -> usize {
        if self.takes_all(step) && self.cached(step).is_none() {
            0
        } else {
            pass.picks
        }
    }

    /// Where the search of a pass leaves its picks. Those that a later cycle needs again to make lists have a place of
    /// their own.
    pub(super) fn picks_of(&self, pass: &Pass, step: &Step<'_>) -> DeviceMutPtr {
        let kept = self.cache.kept_picks[pass.layer].as_ref();
        match kept.filter(|_| self.cached(step).is_some()) {
            Some(kept) => DeviceMutPtr::from_buf(kept),
            None => self.buf.at(self.buf.attention.picks[step.half]),
        }
    }

    /// The index of a pass that searches, and where its keys are.
    pub(super) fn index_of(&self, pass: &Pass) -> Option<(&IndexWeights, &KeyBank)> {
        let index = self.layers[pass.layer].index.as_ref();
        let keys = self.cache.index[pass.layer].as_ref();
        index.zip(keys).filter(|_| pass.searches)
    }

    /// The first part of a pass' attention, up to the search. `input` is the normed residual. Only the queries and the
    /// picks have to last until the second part.
    pub(super) fn search_context(
        &self,
        pass: &Pass,
        input: DevicePtr,
        step: &Step<'_>,
        shared: &mut Shared,
    ) -> Result<()> {
        let (layer, index) = (&self.layers[pass.layer], self.index_of(pass));
        self.project_input(layer, index.map(|i| i.0), input, step)?;
        // Keys and values of this step. A later cycle adds its own to the window only.
        let beside = self.side.helps(step);
        if beside {
            let write = |step: &Step<'_>| self.write_rows(pass, layer, step);
            self.side.run(ROWS_PLACE, step, write)?;
        } else {
            self.write_rows(pass, layer, step)?;
        }
        self.norm_queries(layer, step)?;
        self.project_queries(layer, index.map(|i| i.0), step)?;
        if let Some((index, keys)) = index {
            self.prepare_index(index, keys, step)?;
            if !self.takes_all(step) {
                self.search_index(pass, keys, step, &mut shared.block_map)?;
            }
        }
        if beside {
            self.side.join(ROWS_PLACE, step.stream)?;
        }
        Ok(())
    }

    /// The second part: reads the rows behind the picks. `output` is this rank's part of the sum.
    pub(super) fn read_context(
        &self,
        pass: &Pass,
        output: DeviceMutPtr,
        step: &Step<'_>,
        shared: &mut Shared,
    ) -> Result<()> {
        let (d, layer) = (&self.dims, &self.layers[pass.layer]);
        let parts = &self.buf.attention;
        let heads = parts.heads[step.half];
        if self.makes_lists(pass, step, shared) {
            self.find_rows(pass, step)?;
        }
        // Queries into the latent space, attention there, and back out through the values.
        self.per_head(
            layer,
            (layer.key_fold, heads, parts.q_folded),
            (d.key, d.latent, d.rope),
            step,
        )?;
        self.attend(pass, layer.heads, step)?;
        self.per_head(
            layer,
            (layer.value_unfold, parts.latent, heads),
            (d.latent, d.value, 0),
            step,
        )?;
        self.project_output(layer, output, step)
    }

    /// Everything that reads the input: keys and values, small queries, key and head weights of the
    /// index.
    pub(super) fn project_input(
        &self,
        layer: &GlmLayer,
        index: Option<&IndexWeights>,
        input: DevicePtr,
        step: &Step<'_>,
    ) -> Result<()> {
        let (b, parts) = (&self.buf, &self.buf.attention);
        let mut launch = Fp8TilesLaunch::new(step.dims.num_tokens)
            .plain(&layer.wkv, input, b.at(parts.kv))?
            .plain(&layer.wq_a, input, b.at(parts.q_low))?;
        if let Some(index) = index {
            let (heads, fp16) = (b.at(parts.index_heads), OnecatDtype::ONECAT_DTYPE_FP16);
            launch = launch
                .plain(&index.wk, input, b.at(parts.index_key))?
                .pair_sum(&index.head_weights, input, heads, fp16)?;
        }
        self.multiply(&launch, dense::STREAM, step)
    }

    pub(super) fn norm_queries(&self, layer: &GlmLayer, step: &Step<'_>) -> Result<()> {
        let parts = &self.buf.attention;
        let norm = OnecatRmsNormDesc {
            input: self.buf.at(parts.q_low).as_mut_ptr(),
            weight: layer.q_norm.as_ptr(),
            output: self.buf.at(parts.q_low_norm).as_mut_ptr(),
            num_tokens: step.dims.num_tokens,
            hidden_size: self.dims.q_lora as i32,
            eps: self.dims.rms_eps,
            ..Default::default()
        };
        ops_norm::rms_norm_fp16(&norm, step.stream)
    }

    /// Everything that reads the small queries: those of the heads and of the index.
    pub(super) fn project_queries(
        &self,
        layer: &GlmLayer,
        index: Option<&IndexWeights>,
        step: &Step<'_>,
    ) -> Result<()> {
        let (b, parts) = (&self.buf, &self.buf.attention);
        let input = b.read(parts.q_low_norm);
        let mut launch = Fp8TilesLaunch::new(step.dims.num_tokens);
        launch = launch.plain(&layer.wq_b, input, b.at(parts.heads[step.half]))?;
        if let Some(index) = index {
            launch = launch.plain(&index.wq_b, input, b.at(parts.index_q))?;
        }
        self.multiply(&launch, dense::EVEN, step)
    }

    pub(super) fn project_output(
        &self,
        layer: &GlmLayer,
        output: DeviceMutPtr,
        step: &Step<'_>,
    ) -> Result<()> {
        let values = self.buf.read(self.buf.attention.heads[step.half]);
        let launch = Fp8TilesLaunch::new(step.dims.num_tokens).plain(&layer.wo, values, output)?;
        self.multiply(&launch, dense::EVEN, step)
    }

    pub(super) fn write_rows(&self, pass: &Pass, layer: &GlmLayer, step: &Step<'_>) -> Result<()> {
        let (cache, window) = (&self.cache, pass.has_window());
        let bank = &cache.rows[pass.layer];
        let (slot_base, slot_rows, slot_ring) = if window {
            (cache.plan.ring, cache.shape.ring_len(), 0)
        } else {
            (cache.plan.fine, EXACT, cache.shape.fine_ring_len())
        };
        let desc = OnecatMlaSparseRowWriteDesc {
            kv_raw_fp16: self.buf.at(self.buf.attention.kv).as_mut_ptr(),
            latent_norm_fp16: layer.kv_norm.as_ptr(),
            rope_cos_sin_fp32: self.angles(step),
            latent_u4: bank.latent.as_mut_ptr(),
            rotary_u8: bank.rotary.as_mut_ptr(),
            scales_fp32: bank.scales_mut(),
            block_table: if window {
                ptr::null()
            } else {
                self.block_table()
            },
            state_slots: self.state_slots(),
            token_to_seq: self.token_to_seq(step.first),
            positions: self.positions(step.first),
            num_tokens: step.dims.num_tokens,
            max_blocks_per_seq: step.dims.max_blocks_per_seq,
            block_size: self.dims.block_size,
            slot_base: slot_base as i32,
            slot_rows: slot_rows as i32,
            slot_ring: slot_ring as i32,
            norm_eps: self.dims.rms_eps,
            opens_group: self
                .cached(step)
                .is_some_and(|t| t.opens_group(pass.layer))
                .into(),
            ..Default::default()
        };
        let tiers = self.tiers_of(pass, step).filter(|_| !window);
        ops_sparse::attn_mla_sparse_row_write_int4(&desc, tiers.as_ref(), step.stream)
    }

    fn list_shape(&self, step: &Step<'_>) -> ListShape {
        ListShape {
            picks: picks_to_read(step.dims.max_kv_len, self.dims.index_topk),
            ring: if self.gates.is_empty() {
                0
            } else {
                RING_ENTRIES
            },
        }
    }

    /// Writes the numbers of the rows behind the picks of a pass, or behind the whole context, to a
    /// list that serves all passes with these picks.
    pub(super) fn find_rows(&self, pass: &Pass, step: &Step<'_>) -> Result<()> {
        let (b, plan, all) = (&self.buf, &self.cache.plan, self.takes_all(step));
        let lists = &b.lists[self.lists_of(pass, step)];
        let shape = self.list_shape(step);
        let picks: DevicePtr = if all {
            DevicePtr::from_buf(&b.all_positions)
        } else {
            self.picks_of(pass, step).into()
        };
        let desc = OnecatMlaSparseRowListDesc {
            topk_tokens: picks.as_typed_ptr::<i32>(),
            block_table: self.block_table(),
            state_slots: self.state_slots(),
            token_to_seq: self.token_to_seq(step.first),
            positions: self.positions(step.first),
            row_lists: lists.rows_of(step.first, shape.stride()),
            row_counts: lists.counts_of(step.first),
            num_tokens: step.dims.num_tokens,
            top_k: shape.picks as i32,
            topk_stride: if all { -1 } else { self.dims.index_topk as i32 },
            list_stride: shape.stride() as i32,
            max_blocks_per_seq: step.dims.max_blocks_per_seq,
            block_size: self.dims.block_size,
            fine_base: plan.fine as i32,
            fine_rows: EXACT as i32,
            fine_ring: self.cache.shape.fine_ring_len() as i32,
            fine_last: RECENT as i32,
            ring_base: plan.ring as i32,
            ring_len: if shape.ring > 0 {
                self.cache.shape.ring_len() as i32
            } else {
                0
            },
            ..Default::default()
        };
        let tiers = self.tiers_of(pass, step);
        ops_sparse::attn_mla_sparse_row_list(&desc, tiers.as_ref(), step.stream)?;
        match (self.cached(step), &tiers) {
            (Some(cache), Some(tiers)) => {
                cache.fetch(&self.cache.rows, pass.layer, tiers, step.stream)
            }
            _ => Ok(()),
        }
    }

    pub(super) fn per_head(
        &self,
        layer: &GlmLayer,
        (weight, input, output): (DevicePtr, Part, Part),
        (in_dim, out_dim, rotary_dim): (usize, usize, usize),
        step: &Step<'_>,
    ) -> Result<()> {
        let desc = OnecatHeadLinearDesc {
            input_fp16: self.buf.at(input).as_mut_ptr(),
            weight_packed: weight.as_ptr(),
            rope_cos_sin_fp32: self.angles(step),
            output_fp16: self.buf.at(output).as_mut_ptr(),
            num_tokens: step.dims.num_tokens,
            num_heads: layer.heads,
            in_dim: in_dim as i32,
            out_dim: out_dim as i32,
            rotary_dim: rotary_dim as i32,
        };
        ops_sparse::head_linear_int8(&desc, step.stream)
    }

    pub(super) fn attend(&self, pass: &Pass, heads: i32, step: &Step<'_>) -> Result<()> {
        let (d, parts) = (&self.dims, &self.buf.attention);
        let group = self.buf.heads_at_once as i32;
        if heads <= group {
            return self.attend_with(pass, (parts.q_folded, parts.latent, heads), step);
        }
        let copy =
            |(from, from_heads, from_at), (to, to_heads, to_at), count: i32, width: usize| {
                let width = width as i32;
                let desc = OnecatSliceCopyDesc {
                    src: self.buf.at(from).as_mut_ptr(),
                    dst: self.buf.at(to).as_mut_ptr(),
                    num_rows: step.dims.num_tokens,
                    copy_cols: count * width,
                    src_stride: from_heads * width,
                    src_col_off: from_at * width,
                    dst_stride: to_heads * width,
                    dst_col_off: to_at * width,
                };
                ops_tensor::tensor_slice_copy_fp16(&desc, step.stream)
            };
        for first in (0..heads).step_by(self.buf.heads_at_once) {
            let count = group.min(heads - first);
            let (q, out) = (parts.group_q, parts.group_out);
            copy((parts.q_folded, heads, first), (q, count, 0), count, ROW)?;
            self.attend_with(pass, (q, out, count), step)?;
            copy(
                (out, count, 0),
                (parts.latent, heads, first),
                count,
                d.latent,
            )?;
        }
        Ok(())
    }

    /// Attention of `heads` heads whose queries and results lie together.
    fn attend_with(
        &self,
        pass: &Pass,
        (queries, output, heads): (Part, Part, i32),
        step: &Step<'_>,
    ) -> Result<()> {
        let (d, parts) = (&self.dims, &self.buf.attention);
        let (bank, shape) = (&self.cache.rows[pass.layer], self.list_shape(step));
        let lists = &self.buf.lists[self.lists_of(pass, step)];
        let desc = OnecatMlaSparseInt4Desc {
            q_fp16: self.buf.at(queries).as_mut_ptr(),
            latent_u4: bank.latent.as_ptr(),
            rotary_u8: bank.rotary.as_ptr(),
            scales_fp32: bank.scales_ptr(),
            row_lists: lists.rows_of(step.first, shape.stride()),
            row_counts: lists.counts_of(step.first),
            out_fp16: self.buf.at(output).as_mut_ptr(),
            workspace: self.buf.at(parts.sparse).as_mut_ptr(),
            workspace_bytes: parts.sparse.len,
            num_tokens: step.dims.num_tokens,
            num_heads: heads,
            list_stride: shape.stride() as i32,
            ring_entries: shape.ring as i32,
            with_ring: pass.has_window().into(),
            softmax_scale: ((d.key + d.rope) as f32).powf(-0.5),
            typical_scale: self.layers[pass.layer].latent_scale,
        };
        ops_sparse::attn_mla_sparse_int4(&desc, step.stream)
    }
}

/// How much of a list of picks can hold a position at all.
fn picks_to_read(max_len: i32, list: usize) -> usize {
    match usize::try_from(max_len) {
        Ok(len) if len > 0 => len.next_multiple_of(PICK_GROUP).min(list),
        _ => list,
    }
}

#[cfg(test)]
mod tests {
    use super::{ListShape, longest_list, picks_to_read};

    #[test]
    fn lists_have_room_for_pairs_and_the_ring() {
        // Every one of 128 picks may be a pair, but of 2,048 no more than 64 at the start and 128 at the end.
        let (short, long) = (
            ListShape {
                picks: 128,
                ring: 0,
            },
            ListShape {
                picks: 2048,
                ring: 256,
            },
        );
        assert_eq!((short.stride(), long.stride()), (256, 2496));
        assert_eq!(
            (longest_list(2048, true), longest_list(2048, false)),
            (2496, 2240)
        );
    }

    #[test]
    fn short_contexts_read_short_lists() {
        assert_eq!(picks_to_read(1, 2048), 128);
        assert_eq!(picks_to_read(300, 2048), 384);
        assert_eq!(picks_to_read(2048, 2048), 2048);
        assert_eq!(picks_to_read(500_000, 2048), 2048);
        assert_eq!(picks_to_read(0, 2048), 2048);
    }
}
