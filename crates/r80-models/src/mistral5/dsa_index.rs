// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) 4-head NoPE DSA lightning indexer: query/key projections,
// INT8 key cache, scoring and the global top-K (pure safe Rust, zero unsafe, zero panic).

use std::ptr;

use anyhow::{Result, ensure};
use r80_ops::comm as ops_comm;
use r80_ops::mla as ops_mla;
use r80_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDsaIndexerPrepDesc, OnecatDtype, OnecatLayerNormDesc,
    OnecatMlaIndexInt8Desc, OnecatMlaTopkLocalDesc, OnecatMlaTopkMergeDesc, OnecatStream, Session,
    Sm8Act, Sm8Multi,
};

use crate::LinearWeight;
use crate::blocks::dcp::resolve_idx_active_stride_and_chunk;
use crate::blocks::require_comm;

use super::dsa::{DsaLayerArgs, gemm_fp16_nn};
use super::m8_pack::{M8_PACKED_MAX_TOKENS, forward_m8_packed};
use super::side_lanes::SideLane;
use super::types::{DsaSm8Weights, Mistral5ExecView};
use super::zero_copy::project_dsa_idx_kw;

/// What is already done for the index search when `run_dsa_indexer` starts.
#[derive(Clone, Copy)]
pub(super) struct IndexerInputs<'a> {
    /// `idx_wk` (+ `weights_proj`) in `d_idx_kw`.
    pub(super) kw: bool,
    /// `wq_b(q_input_norm(x))` in `d_idx_q`.
    pub(super) q: bool,
    /// The search runs on this lane. Its AllGather waits for the query AllGather, which was queued
    /// on this stream and uses the same mailbox.
    pub(super) after_query_ag: Option<(&'a SideLane, OnecatStream)>,
}

impl Mistral5ExecView<'_> {
    /// `false` when `max_kv_len <= dsa_topk`: every causal token is in the top-K, so no search runs.
    #[inline]
    pub(super) fn uses_dsa_indexer(&self, args: &DsaLayerArgs<'_>) -> bool {
        !(args.max_kv_len > 0 && args.max_kv_len <= self.shared.dsa_topk.max(1))
    }

    /// LayerNorm of the mixer input for the index query (`d_idx_q_in`).
    pub(super) fn dsa_query_norm(
        &self,
        args: &DsaLayerArgs<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, idx) = (self.shared, &args.dsa.indexer);
        let desc = OnecatLayerNormDesc {
            input: args.normed_attn.as_ptr(),
            weight: idx.q_input_norm_w.as_ptr(),
            bias: idx.q_input_norm_b.as_ptr(),
            output: self.scratch.d_idx_q_in.as_mut_ptr(),
            num_tokens: args.num_tokens,
            hidden_size: sh.ctx.hidden_size,
            eps: sh.dsa_norm_eps,
        };
        ops_mla::layernorm_fp16(&desc, stream)
    }

    /// Adds the index projections to `launch`: `idx_wk` for the key cache and, when a search runs,
    /// `weights_proj` and `wq_b`. Returns whether the query (`d_idx_q`) is among them.
    pub(super) fn add_index_inputs(
        &self,
        launch: Sm8Multi,
        args: &DsaLayerArgs<'_>,
        sm8: &DsaSm8Weights,
    ) -> Result<(Sm8Multi, bool)> {
        let (sh, sc) = (self.shared, self.scratch);
        let (idx_dim, idx_heads) = (sh.dsa_head_dim, sh.dsa_heads);
        let fp16 = OnecatDtype::ONECAT_DTYPE_FP16;
        let k_bytes = (args.num_tokens as usize) * (idx_dim as usize) * 2;
        let w_bytes = (args.num_tokens as usize) * (idx_heads as usize) * 2;
        ensure!(
            k_bytes + w_bytes <= sc.d_idx_kw.len(),
            "Mistral5 DSA d_idx_kw overflow"
        );
        let launch = launch
            .segment(
                DeviceMutPtr::from_buf(&sc.d_idx_kw),
                0,
                idx_dim,
                Sm8Act::None,
                fp16,
            )?
            .part(args.normed_attn, 0, &sm8.idx_wk)?;
        if !self.uses_dsa_indexer(args) {
            return Ok((launch, false));
        }
        let launch = launch
            .segment(
                DeviceMutPtr::from_buf_offset(&sc.d_idx_kw, k_bytes),
                0,
                idx_heads,
                Sm8Act::None,
                fp16,
            )?
            .part(args.normed_attn, 0, &sm8.idx_wproj)?;
        let LinearWeight::Sm8(ref wq_b) = args.dsa.indexer.wq_b else {
            return Ok((launch, false));
        };
        let launch = launch
            .segment(
                DeviceMutPtr::from_buf(&sc.d_idx_q),
                0,
                idx_heads * idx_dim,
                Sm8Act::None,
                fp16,
            )?
            .part(DevicePtr::from_buf(&sc.d_idx_q_in), 0, wq_b)?;
        Ok((launch, true))
    }

    fn run_dsa_indexer_prep(
        &self,
        args: &DsaLayerArgs<'_>,
        weights_raw: *const std::ffi::c_void,
        q_weights_out: *mut f32,
        idx_heads: i32,
        weights_scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc, idx) = (self.shared, self.scratch, &args.dsa.indexer);
        let prep_desc = OnecatDsaIndexerPrepDesc {
            k_raw_fp16: sc.d_idx_kw.as_ptr(),
            k_norm_weight_fp16: idx.k_norm_w.as_ptr(),
            k_norm_bias_fp16: idx.k_norm_b.as_ptr(),
            weights_raw_fp16: weights_raw,
            k_cache_i8: args.kv_layer.idx_k_cache_i8.as_mut_ptr(),
            k_scales_fp32: DeviceMutPtr::from_buf(&args.kv_layer.idx_k_scales_fp32)
                .as_typed_mut_ptr::<f32>(),
            q_weights_out_fp32: q_weights_out,
            block_table: args.block_table.as_typed_ptr::<i32>(),
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            positions: args.positions.as_typed_ptr::<i32>(),
            num_tokens: args.num_tokens,
            idx_heads,
            max_blocks_per_seq: args.max_blocks_per_seq,
            block_size: sh.dsa_kv.block_size,
            dcp_size: sh.dcp_size.max(1) as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            norm_eps: sh.dsa_norm_eps,
            weights_scale,
        };
        ops_mla::dsa_indexer_prep_int8(&prep_desc, stream)
    }

    /// Writes only the DCP-filtered INT8 indexer K cache (used by intermediate KV-only MTP
    /// chunks and by the exact short-context `max_kv_len <= dsa_topk` dense-causal fast path).
    pub(super) fn write_dsa_indexer_k_only(
        &self,
        sess: &Session,
        args: &DsaLayerArgs<'_>,
        k_already_in_scratch: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc, idx) = (self.shared, self.scratch, &args.dsa.indexer);
        let k_bytes = (args.num_tokens as usize) * (sh.dsa_head_dim as usize) * 2;
        ensure!(
            k_bytes <= sc.d_idx_kw.len(),
            "Mistral5 DSA d_idx_kw overflow: need {k_bytes} B > {} B",
            sc.d_idx_kw.len()
        );
        if !k_already_in_scratch {
            if let Some(ref sm8) = args.dsa.sm8_in {
                Sm8Multi::new(args.num_tokens, 0.0)
                    .segment(
                        DeviceMutPtr::from_buf(&sc.d_idx_kw),
                        0,
                        sh.dsa_head_dim,
                        Sm8Act::None,
                        OnecatDtype::ONECAT_DTYPE_FP16,
                    )?
                    .part(args.normed_attn, 0, &sm8.idx_wk)?
                    .run(sess, stream)?;
            } else {
                let wk_ptr = if let Some(ref buf) = idx.wk_weights_proj {
                    DevicePtr::from_buf(buf)
                } else if let Some(ref zc) = args.dsa.zero_copy {
                    zc.idx_wk
                } else {
                    anyhow::bail!("Mistral5 DSA indexer missing wk weight");
                };
                gemm_fp16_nn(
                    sess,
                    args.normed_attn,
                    wk_ptr,
                    DeviceMutPtr::from_buf(&sc.d_idx_kw),
                    args.num_tokens,
                    sh.dsa_head_dim,
                    sh.ctx.hidden_size,
                    stream,
                )?;
            }
        }
        self.run_dsa_indexer_prep(args, ptr::null(), ptr::null_mut(), 0, 0.0, stream)
    }

    /// Runs the 4-head NoPE DSA lightning indexer and writes `[T, dsa_topk]` global token IDs
    /// into `self.scratch.d_idx_topk`. All indexer weights are replicated across TP/DCP.
    /// Returns `true` when `args.max_kv_len <= sh.dsa_topk` (exact dense-causal fast path).
    pub(super) fn run_dsa_indexer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        args: &DsaLayerArgs<'_>,
        ready: IndexerInputs<'_>,
        mode_a_compacted: &mut bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        let (sh, idx, sc) = (self.shared, &args.dsa.indexer, self.scratch);
        let (h, idx_heads, idx_dim) = (sh.ctx.hidden_size, sh.dsa_heads, sh.dsa_head_dim);
        let (topk, dcp, num_tokens_u) = (
            sh.dsa_topk.max(1),
            sh.dcp_size.max(1),
            args.num_tokens as usize,
        );
        let topk_u = topk as usize;

        // Exact short-context fast path: when `max_kv_len <= dsa_topk`, every causal token
        // `0..=pos` is strictly included in top-K. Populate `idx_k_cache_i8` for future
        // long-context decode tokens, then skip q_input_norm, wq_b, weights_proj, indexer
        // scoring, local top-K, pair AllGather, and top-K merge (0-ULP identical attention).
        if !self.uses_dsa_indexer(args) {
            self.write_dsa_indexer_k_only(sess, args, ready.kw, stream)?;
            return Ok(true);
        }

        // 3a. q_input_norm (LayerNorm) + wq_b -> d_idx_q [T, idx_heads, idx_dim] FP16.
        if !ready.q {
            self.dsa_query_norm(args, stream)?;
        }
        if ready.q {
            // Produced by the merged input launch.
        } else if (1..=M8_PACKED_MAX_TOKENS).contains(&args.num_tokens)
            && let Some(ref m8) = idx.wq_b_m8
        {
            forward_m8_packed(
                m8,
                DevicePtr::from_buf(&sc.d_idx_q_in),
                DeviceMutPtr::from_buf(&sc.d_idx_q),
                args.num_tokens,
                stream,
            )?;
        } else {
            idx.wq_b.forward(
                sess,
                sc.d_idx_q_in.as_ptr(),
                sc.d_idx_q.as_mut_ptr(),
                args.num_tokens,
                sc.d_workspace.as_mut_ptr(),
                sc.d_workspace.len(),
                stream,
            )?;
        }

        // 3b. Fused wk_weights_proj [idx_dim + idx_heads, H]: skipped when already produced by
        //     fused 4/5-way M8-packed DSA projection (`kw_ready`).
        let k_bytes = num_tokens_u * (idx_dim as usize) * 2;
        let w_bytes = num_tokens_u * (idx_heads as usize) * 2;
        ensure!(
            k_bytes + w_bytes <= sc.d_idx_kw.len(),
            "Mistral5 DSA d_idx_kw overflow: need {} B > {} B",
            k_bytes + w_bytes,
            sc.d_idx_kw.len()
        );
        let w_raw_mut = DeviceMutPtr::from_buf_offset(&sc.d_idx_kw, k_bytes);
        if !ready.kw {
            project_dsa_idx_kw(
                sess,
                idx.wk_weights_proj.as_ref(),
                args.dsa.zero_copy.as_ref(),
                args.normed_attn,
                &sc.d_idx_kw,
                w_raw_mut,
                args.num_tokens,
                idx_dim,
                idx_heads,
                h,
                stream,
            )?;
        }

        // 3c. K LayerNorm + DCP-filtered per-64-group symmetric INT8 write + Q-weight scaling.
        let q_w_out = DeviceMutPtr::from_buf(&sc.d_idx_q_weights).as_typed_mut_ptr::<f32>();
        let w_scale = ((idx_dim as f32) * (idx_heads as f32)).powf(-0.5);
        self.run_dsa_indexer_prep(
            args,
            w_raw_mut.as_ptr(),
            q_w_out,
            idx_heads,
            w_scale,
            stream,
        )?;

        // 3d. Chunked Mode-A INT8 scoring + local Top-K (+ DCP AllGather & merge when dcp > 1).
        let block_size = sh.dsa_kv.block_size.max(1);
        let max_comp_len = args
            .max_kv_len
            .clamp(1, args.max_blocks_per_seq.saturating_mul(block_size).max(1));
        let max_owned = args
            .max_blocks_per_seq
            .min(sc.idx_max_owned_blocks.max(1) as i32)
            .max(1);
        let score_buf_elems = sc.d_idx_scores.len() / 2;
        let (active_stride, mut chunk) = resolve_idx_active_stride_and_chunk(
            max_comp_len as usize,
            block_size as usize,
            score_buf_elems,
            sc.idx_score_chunk_rows,
        );
        ensure!(
            chunk.saturating_mul(active_stride) <= score_buf_elems,
            "Mistral5 DSA d_idx_scores under-sized: {chunk} * {active_stride} > {score_buf_elems}"
        );
        if dcp > 1 {
            let by_pl = (sc.d_idx_pairs_local.len() / 8)
                .checked_div(topk_u)
                .unwrap_or(1);
            let by_pa = (sc.d_idx_pairs_ag.len() / 8)
                .checked_div(dcp * topk_u)
                .unwrap_or(1);
            chunk = chunk.min(by_pl).min(by_pa).max(1);
        }

        let (q_row_b, w_row_b) = ((idx_heads * idx_dim) as usize * 2, (idx_heads as usize) * 4);
        let mut row_start = 0usize;
        while row_start < num_tokens_u {
            let rows = (num_tokens_u - row_start).min(chunk);
            let q_ptr = DevicePtr::from_buf_offset(&sc.d_idx_q, row_start * q_row_b);
            let w_ptr = DevicePtr::from_buf_offset(&sc.d_idx_q_weights, row_start * w_row_b);
            let t2s_ptr = args.token_to_seq.byte_add(row_start * 4);
            let pos_ptr = args.positions.byte_add(row_start * 4);
            let tk_out = DeviceMutPtr::from_buf_offset(&sc.d_idx_topk, row_start * topk_u * 4);
            // Low 4 bits = 0 (indexer Q/W replicated across TP/DCP); 0x10 reuses owned map.
            let q_flags = if *mode_a_compacted || row_start > 0 {
                0x10
            } else {
                0x00
            };

            let score_desc = OnecatMlaIndexInt8Desc {
                q_idx_fp16: q_ptr.as_ptr(),
                k_idx_cache_i8: args.kv_layer.idx_k_cache_i8.as_ptr(),
                k_idx_scales_fp32: DevicePtr::from_buf(&args.kv_layer.idx_k_scales_fp32)
                    .as_typed_ptr::<f32>(),
                q_weights_fp32: w_ptr.as_typed_ptr::<f32>(),
                block_table: args.block_table.as_typed_ptr::<i32>(),
                token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                positions: pos_ptr.as_typed_ptr::<i32>(),
                out_scores_fp16: sc.d_idx_scores.as_mut_ptr(),
                out_owned_lb: DeviceMutPtr::from_buf(&sc.d_idx_owned_lb).as_typed_mut_ptr::<i32>(),
                out_owned_counts: DeviceMutPtr::from_buf(&sc.d_idx_owned_counts)
                    .as_typed_mut_ptr::<i32>(),
                num_seqs: args.num_seqs,
                num_rows: rows as i32,
                idx_heads,
                page_size_comp: block_size,
                max_blocks_per_seq: args.max_blocks_per_seq,
                max_owned_blocks: max_owned,
                ratio: 1,
                max_comp_len,
                score_stride: active_stride as i32,
                dcp_size: dcp as i32,
                dcp_rank: sh.dcp_rank as i32,
                virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
                phys_dummy_block: sh.dsa_kv.phys_dummy_block,
                q_is_ag_layout: q_flags,
                ..Default::default()
            };
            ops_mla::attn_mla_index_score_int8_dcp(sess, &score_desc, stream)?;
            *mode_a_compacted = true;

            let topk_desc = OnecatMlaTopkLocalDesc {
                scores_fp16: sc.d_idx_scores.as_ptr(),
                token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                positions: pos_ptr.as_typed_ptr::<i32>(),
                owned_lb: DevicePtr::from_buf(&sc.d_idx_owned_lb).as_typed_ptr::<i32>(),
                owned_counts: DevicePtr::from_buf(&sc.d_idx_owned_counts).as_typed_ptr::<i32>(),
                out_topk_i32: if dcp > 1 {
                    ptr::null_mut()
                } else {
                    tk_out.as_typed_mut_ptr::<i32>()
                },
                out_pairs_u64: if dcp > 1 {
                    DeviceMutPtr::from_buf(&sc.d_idx_pairs_local).as_typed_mut_ptr::<u64>()
                } else {
                    ptr::null_mut()
                },
                num_rows: rows as i32,
                score_stride: active_stride as i32,
                max_owned_blocks: max_owned,
                page_size_comp: block_size,
                ratio: 1,
                elem_group_size: 1,
                topk,
                ..Default::default()
            };
            ops_mla::attn_mla_index_topk_local(&topk_desc, stream)?;

            if dcp > 1 {
                let comm_ref = require_comm(comm, "Mistral5 DSA topk pairs AllGather")?;
                if row_start == 0
                    && let Some((lane, main)) = ready.after_query_ag
                {
                    lane.fork(main)?;
                }
                ops_comm::all_gather(
                    comm_ref,
                    DevicePtr::from_buf(&sc.d_idx_pairs_local),
                    DeviceMutPtr::from_buf(&sc.d_idx_pairs_ag),
                    rows * topk_u * 8,
                    OnecatDtype::ONECAT_DTYPE_UINT8,
                    stream,
                )?;
                let merge_desc = OnecatMlaTopkMergeDesc {
                    gathered_pairs_u64: DevicePtr::from_buf(&sc.d_idx_pairs_ag)
                        .as_typed_ptr::<u64>(),
                    out_topk_i32: tk_out.as_typed_mut_ptr::<i32>(),
                    num_rows: rows as i32,
                    dcp_size: dcp as i32,
                    topk,
                    sort_ascending: 0,
                };
                ops_mla::attn_mla_index_topk_merge(&merge_desc, stream)?;
            }
            row_start += rows;
        }
        Ok(false)
    }
}
