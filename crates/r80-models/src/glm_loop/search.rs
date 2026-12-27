// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 index search: the positions that every token reads, out of its whole context.
//
// All cards of a stage hold all keys, and the work grows with the context. So in long contexts each card searches for a
// part of the tokens and gets the picks of the others.

use std::ops::Range;
use std::ptr;

use anyhow::{Result, ensure};
use r80_ops::comm as ops_comm;
use r80_ops::mla as ops_mla;
use r80_ops::mla_sparse as ops_sparse;
use r80_ops::{
    DeviceMutPtr, DevicePtr, OnecatMlaIndexInt8Desc, OnecatMlaTopkLocalDesc,
    OnecatRotaryIndexPrepDesc,
};

use crate::GraphCaptureDims;
use crate::blocks::dcp::resolve_idx_active_stride_and_chunk;
use crate::blocks::require_comm;

use super::GlmLoopRank;
use super::cache::KeyBank;
use super::forward::Step;
use super::schedule::Pass;
use super::weights::IndexWeights;

/// Tells the score kernel that the queries are INT8 and their scales part of the weights.
const INT8_QUERIES: i32 = 2;
/// Tells the score kernel that its map of blocks is still the one of this step.
const BLOCK_MAP_READY: i32 = 0x10;

/// Cards that share the searches of a step with `rows` tokens behind up to `positions` others. An exchange over NVLink
/// is worth it as soon as a search takes some 40 us. Between three cards one may have a link with a quarter of the
/// lanes, where 1,000 rows take as long as a third of a search among 30,000 positions, and the sums need it too.
fn searchers(ranks: usize, rows: usize, positions: usize) -> usize {
    let pays = match ranks {
        2 => rows >= ranks && rows * positions >= 1 << 19,
        3 => positions >= 48 << 10 && rows * positions >= 1 << 23,
        _ => false,
    };
    if pays { ranks } else { 1 }
}

/// The rows of a step for which card `rank` searches. All shares are as long as the first, but for the last ones.
fn share(rank: usize, searchers: usize, rows: usize) -> Range<usize> {
    if searchers == 1 {
        return 0..rows;
    }
    let each = rows.div_ceil(searchers);
    (rank * each).min(rows)..((rank + 1) * each).min(rows)
}

impl GlmLoopRank {
    /// Cards that share each search of a step.
    pub(super) fn searchers(&self, dims: &GraphCaptureDims) -> usize {
        let count = |n: i32| usize::try_from(n).unwrap_or(0);
        let rows = count(dims.num_tokens);
        match self.share_searches {
            Some(false) => 1,
            Some(true) if (2..=3).contains(&self.tp_size) && rows >= self.tp_size => self.tp_size,
            _ => searchers(self.tp_size, rows, count(dims.max_kv_len)),
        }
    }

    /// Whether the cards still have to exchange the picks of a pass after they have searched.
    pub(super) fn shares_picks(&self, pass: &Pass, step: &Step<'_>) -> bool {
        step.searchers > 1 && self.index_of(pass).is_some() && !self.takes_all(step)
    }

    /// Every card gets the picks that the others have found.
    pub(super) fn exchange_picks(&self, pass: &Pass, step: &Step<'_>) -> Result<()> {
        ops_comm::all_gather_positions(
            require_comm(step.comm, "GLM-5.4 index search")?,
            self.picks_of(pass, step),
            step.dims.num_tokens,
            self.dims.index_topk as i32,
            step.stream,
        )
    }

    /// Stores this step's index keys and gets the queries ready.
    pub(super) fn prepare_index(
        &self,
        index: &IndexWeights,
        keys: &KeyBank,
        step: &Step<'_>,
    ) -> Result<()> {
        let (d, b, parts) = (&self.dims, &self.buf, &self.buf.attention);
        let desc = OnecatRotaryIndexPrepDesc {
            k_raw_fp16: b.at(parts.index_key).as_mut_ptr(),
            k_norm_weight_fp32: index.k_norm.as_typed_ptr::<f32>(),
            k_norm_bias_fp32: index.k_bias.as_typed_ptr::<f32>(),
            weights_raw_fp16: b.at(parts.index_heads).as_mut_ptr(),
            rope_cos_sin_fp32: self.angles(step),
            q_raw_fp16: b.read(parts.index_q).as_ptr(),
            q_out_i8: b.at(parts.index_q8).as_mut_ptr(),
            k_cache_i8: keys.keys.as_mut_ptr(),
            k_scales_fp32: DeviceMutPtr::from_buf(&keys.scales).as_typed_mut_ptr::<f32>(),
            q_weights_out_fp32: b.at(parts.index_w).as_typed_mut_ptr::<f32>(),
            block_table: self.block_table(),
            token_to_seq: self.token_to_seq(step.first),
            positions: self.positions(step.first),
            num_tokens: step.dims.num_tokens,
            idx_heads: d.index_heads as i32,
            max_blocks_per_seq: step.dims.max_blocks_per_seq,
            block_size: d.block_size,
            norm_eps: d.index_eps,
            // Of the head weights and of the dot products, which keep their sign either way.
            weights_scale: ((d.index_heads * d.index_dim) as f32).powf(-0.5),
        };
        ops_sparse::attn_rotary_index_prep_int8(&desc, step.stream)
    }

    /// Scores the whole context for every token of this card's share and writes the best positions to the picks of
    /// the pass.
    pub(super) fn search_index(
        &self,
        pass: &Pass,
        keys: &KeyBank,
        step: &Step<'_>,
        block_map_ready: &mut bool,
    ) -> Result<()> {
        let (d, b, parts) = (&self.dims, &self.buf, &self.buf.attention);
        let own = share(self.rank, step.searchers, step.rows());
        let table_blocks = step.dims.max_blocks_per_seq;
        let max_len = step
            .dims
            .max_kv_len
            .clamp(1, table_blocks.saturating_mul(d.block_size).max(1));
        let (stride, chunk) = resolve_idx_active_stride_and_chunk(
            max_len as usize,
            d.block_size as usize,
            parts.scores.len / 2,
            own.len(),
        );
        ensure!(
            stride >= max_len as usize,
            "the scores of {max_len} positions do not fit"
        );
        let owned = DeviceMutPtr::from_buf(&b.owned_blocks).as_typed_mut_ptr::<i32>();
        let counts = DeviceMutPtr::from_buf(&b.owned_counts).as_typed_mut_ptr::<i32>();
        let (q_row, w_row) = (d.index_heads * d.index_dim, d.index_heads * 4);
        let mut first = own.start;
        while first < own.end {
            let rows = (own.end - first).min(chunk);
            let score = OnecatMlaIndexInt8Desc {
                q_idx_fp16: b.read(parts.index_q8).byte_add(first * q_row).as_ptr(),
                k_idx_cache_i8: keys.keys.as_ptr(),
                k_idx_scales_fp32: DevicePtr::from_buf(&keys.scales).as_typed_ptr::<f32>(),
                q_weights_fp32: b
                    .read(parts.index_w)
                    .byte_add(first * w_row)
                    .as_typed_ptr::<f32>(),
                block_table: self.block_table(),
                token_to_seq: self.token_to_seq(step.first + first),
                positions: self.positions(step.first + first),
                out_scores_fp16: b.at(parts.scores).as_mut_ptr(),
                out_owned_lb: owned,
                out_owned_counts: counts,
                num_seqs: step.dims.num_seqs,
                num_rows: rows as i32,
                idx_heads: d.index_heads as i32,
                page_size_comp: d.block_size,
                max_blocks_per_seq: table_blocks,
                max_owned_blocks: table_blocks,
                ratio: 1,
                max_comp_len: max_len,
                score_stride: stride as i32,
                dcp_size: 1,
                dcp_rank: 0,
                virtual_dummy_block: self.cache.dummy_block(),
                phys_dummy_block: self.cache.dummy_block(),
                q_is_ag_layout: INT8_QUERIES | if *block_map_ready { BLOCK_MAP_READY } else { 0 },
                ..Default::default()
            };
            ops_mla::attn_mla_index_score_int8_dcp(step.sess, &score, step.stream)?;
            *block_map_ready = true;
            let best = OnecatMlaTopkLocalDesc {
                scores_fp16: b.at(parts.scores).as_mut_ptr(),
                token_to_seq: self.token_to_seq(step.first + first),
                positions: self.positions(step.first + first),
                owned_lb: owned,
                owned_counts: counts,
                out_topk_i32: self
                    .picks_of(pass, step)
                    .byte_add(first * d.index_topk * 4)
                    .as_typed_mut_ptr::<i32>(),
                out_pairs_u64: ptr::null_mut(),
                num_rows: rows as i32,
                score_stride: stride as i32,
                max_owned_blocks: table_blocks,
                page_size_comp: d.block_size,
                ratio: 1,
                elem_group_size: 1,
                topk: d.index_topk as i32,
                ..Default::default()
            };
            ops_mla::attn_mla_index_topk_local(&best, step.stream)?;
            first += rows;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{searchers, share};

    #[test]
    fn shares_cover_every_row_once() {
        for ranks in 1..=3 {
            for rows in [1, 2, 3, 7, 8, 341, 1024, 2047] {
                let shares: Vec<_> = (0..ranks).map(|r| share(r, ranks, rows)).collect();
                assert_eq!((shares[0].start, shares[ranks - 1].end), (0, rows));
                assert!(
                    shares.windows(2).all(|w| w[0].end == w[1].start),
                    "{shares:?}"
                );
            }
        }
        // Without help each card searches for all rows.
        assert_eq!(share(2, 1, 100), 0..100);
    }

    #[test]
    fn cards_share_long_searches_only() {
        assert_eq!(searchers(1, 2048, 300_000), 1);
        assert_eq!((searchers(2, 8, 30_000), searchers(2, 8, 70_000)), (1, 2));
        assert_eq!((searchers(2, 1, 1 << 20), searchers(2, 2048, 3000)), (1, 2));
        assert_eq!(
            (searchers(3, 1024, 30_000), searchers(3, 1024, 60_000)),
            (1, 3)
        );
        // The few rows of a recorded step do not go through the copy engines.
        assert_eq!(
            (searchers(3, 8, 300_000), searchers(3, 256, 60_000)),
            (1, 3)
        );
    }
}
