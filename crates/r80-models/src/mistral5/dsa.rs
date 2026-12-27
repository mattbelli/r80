// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) 4-Head NoPE DSA Lightning Indexer &
// DCP Token-Sparse MQA-1 (D=256) Attention (pure safe Rust, zero unsafe, zero panic).

use std::ptr;

use anyhow::{Result, ensure};
use r80_ops::attention as ops_attn;
use r80_ops::comm as ops_comm;
use r80_ops::linear as ops_linear;
use r80_ops::mla as ops_mla;
use r80_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDcpLseCombineDesc, OnecatDcpMqaKvWriteDesc,
    OnecatDcpTokenSparseMqaDesc, OnecatDtype, OnecatGemmFp16Desc, OnecatKvCodec, OnecatStream,
    Session, Sm8Act, Sm8Multi,
};

use crate::blocks::require_comm;

use super::dsa_index::IndexerInputs;
use super::m8_pack::{M8_PACKED_MAX_TOKENS, forward_m8_packed, forward_m8_packed_split};
use super::side_lanes::{MoeFork, SideLane, lane_workspace_offset};
use super::types::{Mistral5DsaKvLayer, Mistral5DsaWeights, Mistral5ExecView};
use super::zero_copy::{project_dsa_kv_zero_copy, project_dsa_qkv_unfused};

/// Reusable input descriptor for one Mistral 5 DSA attention layer (trunk or MTP).
pub(super) struct DsaLayerArgs<'a> {
    pub(super) dsa: &'a Mistral5DsaWeights,
    pub(super) kv_layer: &'a Mistral5DsaKvLayer,
    pub(super) kv_codec: OnecatKvCodec,
    pub(super) normed_attn: DevicePtr,
    pub(super) block_table: DevicePtr,
    pub(super) token_to_seq: DevicePtr,
    pub(super) positions: DevicePtr,
    pub(super) seq_lens: DevicePtr,
    pub(super) out_attn: DeviceMutPtr,
    pub(super) num_seqs: i32,
    pub(super) num_tokens: i32,
    pub(super) max_q_len: i32,
    pub(super) max_kv_len: i32,
    pub(super) max_blocks_per_seq: i32,
    pub(super) defer_output_ar: bool,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn gemm_fp16_nn(
    sess: &Session,
    a: DevicePtr,
    b: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatGemmFp16Desc {
        a: a.as_ptr(),
        b: b.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n,
        k,
        alpha: 1.0,
        accumulate_fp32: true,
        ..Default::default()
    };
    ops_linear::gemm_fp16(sess, &desc, stream)
}

impl Mistral5ExecView<'_> {
    /// Executes one Mistral 5 4-head NoPE DSA + DCP Token-Sparse MQA-1 (`D=256`) layer.
    /// Shared by all 8 trunk DSA layers (`self.shared.dsa_kv.kv_codec`) and MTP3 (`ONECAT_KV_FP16`).
    pub(super) fn forward_dsa_layer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        args: &DsaLayerArgs<'_>,
        fork: Option<&MoeFork<'_>>,
        mode_a_compacted: &mut bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if args.num_seqs <= 0 || args.num_tokens <= 0 {
            return Ok(());
        }
        let sh = self.shared;
        let dcp = sh.dcp_size.max(1);
        ensure!(
            dcp == 1 || dcp == sh.ctx.tp_size,
            "Mistral5 DSA requires dcp_size ({dcp}) == 1 or tp_size ({})",
            sh.ctx.tp_size
        );

        let (h, head_dim, local_q_heads) = (sh.ctx.hidden_size, sh.head_dim, sh.local_q_heads);
        let (local_q_dim, kv_dim) = (local_q_heads * head_dim, 2 * head_dim);
        let num_tokens_u = args.num_tokens as usize;
        let sc = self.scratch;
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        let ws_bytes = match fork {
            Some(_) => lane_workspace_offset(sc),
            None => sc.d_workspace.len(),
        };

        // 1. Exact-FP16 fused 4/5-way M8-packed [wq, wkv, idx_wk, idx_wproj, pad] for 1 <= M <= 32,
        //    falling back to unfused row-major wqkv GEMMs for prefill (M > 32).
        let use_m8 = (1..=M8_PACKED_MAX_TOKENS).contains(&args.num_tokens);
        let mut idx_q_ready = false;
        // On decode steps the index search runs on its own lane, from the start of the layer.
        let search_lane = self.index_lane(comm, args);
        let search = match search_lane {
            Some(lane) => lane.fork(stream)?,
            None => stream,
        };
        let (q_src_in_qkv, k_src_ptr, v_src_ptr, kv_stride, kw_ready) =
            if let Some(ref sm8) = args.dsa.sm8_in {
                let fp16 = OnecatDtype::ONECAT_DTYPE_FP16;
                let k_out = DeviceMutPtr::from_buf(&sc.d_dsa_qkv);
                let v_out = DeviceMutPtr::from_buf_offset(&sc.d_dsa_qkv, (head_dim as usize) * 2);
                let mut inputs = Sm8Multi::new(args.num_tokens, 0.0)
                    .segment(
                        DeviceMutPtr::from_buf(&sc.d_dsa_out),
                        0,
                        local_q_dim,
                        Sm8Act::None,
                        fp16,
                    )?
                    .part(args.normed_attn, 0, &sm8.wq)?
                    .segment(k_out, kv_dim, head_dim, Sm8Act::None, fp16)?
                    .part(args.normed_attn, 0, &sm8.wk)?
                    .segment(v_out, kv_dim, head_dim, Sm8Act::None, fp16)?
                    .part(args.normed_attn, 0, &sm8.wv)?;
                if self.uses_dsa_indexer(args) {
                    self.dsa_query_norm(args, search)?;
                }
                if search_lane.is_some() {
                    let (launch, q) =
                        self.add_index_inputs(Sm8Multi::new(args.num_tokens, 0.0), args, sm8)?;
                    launch.run(sess, search)?;
                    idx_q_ready = q;
                } else {
                    (inputs, idx_q_ready) = self.add_index_inputs(inputs, args, sm8)?;
                }
                if let Some(f) = fork {
                    inputs = f.add_inputs(inputs, sc, sh.moe_latent_dim, sh.num_experts)?;
                }
                inputs.run(sess, stream)?;
                if let Some(f) = fork {
                    self.start_moe_fork(sess, f, args.num_tokens, false, stream)?;
                }
                (
                    false,
                    sc.d_dsa_qkv.as_ptr(),
                    v_out.as_const().as_ptr(),
                    kv_dim,
                    true,
                )
            } else if use_m8 && let Some(ref f) = args.dsa.wqkv_idx_m8 {
                let k_bytes = num_tokens_u * (f.idx_dim as usize) * 2;
                let w_bytes = num_tokens_u * (f.idx_heads as usize) * 2;
                ensure!(
                    k_bytes + w_bytes <= sc.d_idx_kw.len(),
                    "Mistral5 DSA d_idx_kw overflow"
                );
                let outs = [
                    DeviceMutPtr::from_buf(&sc.d_dsa_out),
                    DeviceMutPtr::from_buf(&sc.d_dsa_qkv),
                    DeviceMutPtr::from_buf(&sc.d_idx_kw),
                    DeviceMutPtr::from_buf_offset(&sc.d_idx_kw, k_bytes),
                    DeviceMutPtr::from_buf(&sc.d_update_tmp),
                ];
                let dims = [f.q_dim, f.kv_dim, f.idx_dim, f.idx_heads, f.pad_rows];
                let n_outs = if f.pad_rows > 0 { 5 } else { 4 };
                forward_m8_packed_split(
                    &f.weight,
                    args.normed_attn,
                    &outs[..n_outs],
                    &dims[..n_outs],
                    args.num_tokens,
                    stream,
                )?;
                (
                    false,
                    sc.d_dsa_qkv.as_ptr(),
                    DevicePtr::from_buf_offset(&sc.d_dsa_qkv, (head_dim as usize) * 2).as_ptr(),
                    kv_dim,
                    true,
                )
            } else {
                let (q_in_qkv, kp, vp, kvs) = project_dsa_qkv_unfused(
                    sess,
                    args.dsa.wqkv.as_ref(),
                    args.dsa.zero_copy.as_ref(),
                    args.normed_attn,
                    &sc.d_dsa_out,
                    &sc.d_dsa_qkv,
                    args.num_tokens,
                    local_q_dim,
                    head_dim,
                    h,
                    stream,
                )?;
                (q_in_qkv, kp, vp, kvs, false)
            };

        // 2. DCP-filtered MQA-1 KV cache write (FP16 / UE8M0 FP8 E4M3 / INT8).
        self.write_dsa_kv(args, k_src_ptr, v_src_ptr, kv_stride, stream)?;
        if let (Some(_), Some(c)) = (search_lane, comm) {
            self.gather_dsa_query(c, &sc.d_dsa_out, num_tokens_u, stream)?;
        }
        let ready = IndexerInputs {
            kw: kw_ready,
            q: idx_q_ready,
            after_query_ag: search_lane.map(|lane| (lane, stream)),
        };

        // 3. 4-head NoPE DSA Lightning Indexer -> d_idx_topk [T, dsa_topk] global token IDs
        //    (returns `dense_causal = true` when `max_kv_len <= dsa_topk`, skipping indexer
        //    scoring/topk/AG/merge while still populating `idx_k_cache_i8` for future tokens).
        let dense_causal =
            self.run_dsa_indexer(sess, comm, args, ready, mode_a_compacted, search)?;
        if let Some(lane) = search_lane {
            lane.finish()?;
            lane.join(stream)?;
        }

        // 4. DCP Token-Sparse MQA-1 D=256 attention + optional LSE combine.
        let attn_out_src = self.run_dsa_sparse_mqa(
            comm,
            args,
            (local_q_heads, head_dim, local_q_dim),
            q_src_in_qkv,
            search_lane.is_some(),
            dense_causal,
            dcp,
            num_tokens_u,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        // 5. Row-sharded o_proj [H, local_q_dim] -> out_attn [T, H] + TP AllReduce.
        if use_m8 && let Some(ref m8) = args.dsa.o_proj_m8 {
            forward_m8_packed(m8, attn_out_src, args.out_attn, args.num_tokens, stream)?;
        } else {
            args.dsa.o_proj.forward(
                sess,
                attn_out_src.as_ptr(),
                args.out_attn.as_mut_ptr(),
                args.num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
        }
        if sh.ctx.tp_size > 1 && !args.defer_output_ar {
            let comm_ref = require_comm(comm, "Mistral5 DSA o_proj AllReduce")?;
            ops_comm::all_reduce(
                comm_ref,
                args.out_attn.as_const(),
                args.out_attn,
                num_tokens_u * (h as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        Ok(())
    }

    /// KV-only DSA pass for intermediate MTP prefill chunks (`!produces_output`) and the Mini-PD
    /// prefill lane: projects ONLY `wkv` + `idx_wk` and populates the DCP-sharded KV cache + INT8
    /// indexer K cache, skipping `wq`, `wq_b`, indexer scoring/TopK/AG/merge, sparse MQA, A2A,
    /// `o_proj`, and TP AllReduce.
    pub(super) fn forward_dsa_kv_only(
        &self,
        sess: &Session,
        args: &DsaLayerArgs<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        if args.num_seqs <= 0 || args.num_tokens <= 0 {
            return Ok(());
        }
        let (sh, sc) = (self.shared, self.scratch);
        let dcp = sh.dcp_size.max(1);
        ensure!(
            dcp == 1 || dcp == sh.ctx.tp_size,
            "Mistral5 DSA requires dcp_size ({dcp}) == 1 or tp_size ({})",
            sh.ctx.tp_size
        );
        let (h, head_dim, local_q_heads) = (sh.ctx.hidden_size, sh.head_dim, sh.local_q_heads);
        let (local_q_dim, kv_dim) = (local_q_heads * head_dim, 2 * head_dim);

        // 1 & 2. Project only [wk, wv] (+ idx_wk in SM8 mode) -> DCP-filtered MQA-1 KV cache write.
        let mut idx_k_ready = false;
        let (k_ptr, v_ptr, kv_stride) = if let Some(ref sm8) = args.dsa.sm8_in {
            let fp16 = OnecatDtype::ONECAT_DTYPE_FP16;
            Sm8Multi::new(args.num_tokens, 0.0)
                .segment(
                    DeviceMutPtr::from_buf(&sc.d_dsa_qkv),
                    kv_dim,
                    head_dim,
                    Sm8Act::None,
                    fp16,
                )?
                .part(args.normed_attn, 0, &sm8.wk)?
                .segment(
                    DeviceMutPtr::from_buf_offset(&sc.d_dsa_qkv, (head_dim as usize) * 2),
                    kv_dim,
                    head_dim,
                    Sm8Act::None,
                    fp16,
                )?
                .part(args.normed_attn, 0, &sm8.wv)?
                .segment(
                    DeviceMutPtr::from_buf(&sc.d_idx_kw),
                    0,
                    sh.dsa_head_dim,
                    Sm8Act::None,
                    fp16,
                )?
                .part(args.normed_attn, 0, &sm8.idx_wk)?
                .run(sess, stream)?;
            idx_k_ready = true;
            (
                sc.d_dsa_qkv.as_ptr(),
                DevicePtr::from_buf_offset(&sc.d_dsa_qkv, (head_dim as usize) * 2).as_ptr(),
                kv_dim,
            )
        } else if let Some(ref wqkv_buf) = args.dsa.wqkv {
            gemm_fp16_nn(
                sess,
                args.normed_attn,
                DevicePtr::from_buf_offset(wqkv_buf, (local_q_dim as usize) * (h as usize) * 2),
                DeviceMutPtr::from_buf(&sc.d_dsa_qkv),
                args.num_tokens,
                kv_dim,
                h,
                stream,
            )?;
            (
                sc.d_dsa_qkv.as_ptr(),
                DevicePtr::from_buf_offset(&sc.d_dsa_qkv, (head_dim as usize) * 2).as_ptr(),
                kv_dim,
            )
        } else if let Some(ref zc) = args.dsa.zero_copy {
            project_dsa_kv_zero_copy(
                sess,
                zc,
                args.normed_attn,
                &sc.d_dsa_qkv,
                args.num_tokens,
                head_dim,
                h,
                stream,
            )?
        } else {
            anyhow::bail!("Mistral5 DSA KV-only missing wqkv and zero_copy views");
        };
        self.write_dsa_kv(args, k_ptr, v_ptr, kv_stride, stream)?;

        // 3 & 4. Indexer K projection + LayerNorm + DCP-filtered per-64-group INT8 write.
        self.write_dsa_indexer_k_only(sess, args, idx_k_ready, stream)
    }

    fn write_dsa_kv(
        &self,
        args: &DsaLayerArgs<'_>,
        k_src_fp16: *const std::ffi::c_void,
        v_src_fp16: *const std::ffi::c_void,
        kv_stride: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let kv_desc = OnecatDcpMqaKvWriteDesc {
            k_src_fp16,
            v_src_fp16,
            k_cache: args.kv_layer.k_cache.as_mut_ptr(),
            v_cache: args.kv_layer.v_cache.as_mut_ptr(),
            k_scales: DeviceMutPtr::from_opt_buf(args.kv_layer.k_scales.as_ref())
                .as_typed_mut_ptr::<f32>(),
            v_scales: DeviceMutPtr::from_opt_buf(args.kv_layer.v_scales.as_ref())
                .as_typed_mut_ptr::<f32>(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            positions: args.positions.as_typed_ptr::<i32>(),
            num_tokens: args.num_tokens,
            k_row_stride: kv_stride,
            v_row_stride: kv_stride,
            num_kv_heads: 1,
            head_dim: sh.head_dim,
            max_blocks_per_seq: args.max_blocks_per_seq,
            block_size: sh.dsa_kv.block_size,
            dcp_size: sh.dcp_size.max(1) as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            kv_codec: args.kv_codec as i32,
            fp8_amax_floor: 0.0,
        };
        ops_mla::dcp_mqa_kv_write(&kv_desc, stream)
    }

    /// The lane for the index search on decode steps of SM8 packs. Needs an SM8 `wq_b` too: any other
    /// kind would use the whole workspace, and the expert lane works in its upper half meanwhile.
    fn index_lane(&self, comm: Option<&Comm>, args: &DsaLayerArgs<'_>) -> Option<&SideLane> {
        let split = self.shared.dcp_size > 1
            && args.num_tokens <= 64
            && comm.is_some()
            && args.dsa.sm8_in.is_some()
            && matches!(args.dsa.indexer.wq_b, crate::LinearWeight::Sm8(_));
        self.lanes.filter(|_| split).map(|lanes| &lanes.dsa)
    }

    /// AllGather of the rank-local query heads into `d_dsa_q_ag`.
    fn gather_dsa_query(
        &self,
        comm: &Comm,
        q_local: &DeviceBuffer,
        num_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let q_dim = (self.shared.local_q_heads * self.shared.head_dim) as usize;
        ops_comm::all_gather(
            comm,
            DevicePtr::from_buf(q_local),
            DeviceMutPtr::from_buf(&self.scratch.d_dsa_q_ag),
            num_tokens * q_dim,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }

    /// Executes DCP Token-Sparse MQA-1 `D=256` attention (`q` in `self.scratch.d_dsa_out`)
    /// and returns a device pointer to the contiguous `[T, local_q_dim]` FP16 attention output.
    #[allow(clippy::too_many_arguments)]
    fn run_dsa_sparse_mqa(
        &self,
        comm: Option<&Comm>,
        args: &DsaLayerArgs<'_>,
        q_geom: (i32, i32, i32),
        q_src_in_qkv: bool,
        q_gathered: bool,
        dense_causal: bool,
        dcp: usize,
        num_tokens_u: usize,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let (local_q_heads, head_dim, local_q_dim) = q_geom;
        let (sh, sc) = (self.shared, self.scratch);
        let q_slice_elems = num_tokens_u * (local_q_dim as usize);
        let q_local_buf = if q_src_in_qkv {
            &sc.d_dsa_qkv
        } else {
            &sc.d_dsa_out
        };
        let non_q_buf = if q_src_in_qkv {
            &sc.d_dsa_out
        } else {
            &sc.d_dsa_qkv
        };
        let out_chunk_b = (q_slice_elems * 2).next_multiple_of(16);
        let lse_chunk_b = (num_tokens_u * (local_q_heads as usize) * 4).next_multiple_of(16);
        let peer_stride_b = out_chunk_b + lse_chunk_b;
        let (q_ptr, out_local, lse_local, q_is_ag, peer_stride_i64) = if dcp > 1 {
            if !q_gathered {
                let comm_ref = require_comm(comm, "Mistral5 DCP Q AllGather")?;
                self.gather_dsa_query(comm_ref, q_local_buf, num_tokens_u, stream)?;
            }
            (
                sc.d_dsa_q_ag.as_ptr(),
                sc.d_dsa_out_local.as_mut_ptr(),
                DeviceMutPtr::from_buf_offset(&sc.d_dsa_out_local, out_chunk_b)
                    .as_typed_mut_ptr::<f32>(),
                1,
                peer_stride_b as i64,
            )
        } else {
            // Zero aliasing: write attention output into whichever of d_dsa_out / d_dsa_qkv does not hold Q.
            (
                q_local_buf.as_ptr(),
                non_q_buf.as_mut_ptr(),
                ptr::null_mut(),
                0,
                0,
            )
        };

        let topk_ptr = if dense_causal {
            ptr::null()
        } else {
            DevicePtr::from_buf(&sc.d_idx_topk).as_typed_ptr::<i32>()
        };
        let mqa_desc = OnecatDcpTokenSparseMqaDesc {
            q: q_ptr,
            k_cache: args.kv_layer.k_cache.as_ptr(),
            v_cache: args.kv_layer.v_cache.as_ptr(),
            k_scales: DevicePtr::from_opt_buf(args.kv_layer.k_scales.as_ref())
                .as_typed_ptr::<f32>(),
            v_scales: DevicePtr::from_opt_buf(args.kv_layer.v_scales.as_ref())
                .as_typed_ptr::<f32>(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            topk_tokens: topk_ptr,
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            seq_lens: args.seq_lens.as_typed_ptr::<i32>(),
            query_positions: args.positions.as_typed_ptr::<i32>(),
            out_local,
            lse_local,
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            peer_stride_bytes: peer_stride_i64,
            num_seqs: args.num_seqs,
            num_tokens: args.num_tokens,
            max_q_len: args.max_q_len,
            top_k: sh.dsa_topk,
            topk_stride: if dense_causal { -1 } else { sh.dsa_topk },
            max_blocks_per_seq: args.max_blocks_per_seq,
            num_q_heads: local_q_heads,
            num_kv_heads: 1,
            head_dim,
            block_size: sh.dsa_kv.block_size,
            dcp_size: dcp as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            q_is_ag_layout: q_is_ag,
            softmax_scale: (head_dim as f32).powf(-0.5),
            kv_codec: args.kv_codec,
        };
        ops_attn::attn_dcp_token_sparse_mqa(&mqa_desc, stream)?;
        if dcp == 1 {
            return Ok(DevicePtr::from_buf(non_q_buf));
        }

        // Single fused NVLink AllToAll exchanging packed `[O_peer, LSE_peer]` per shard (1 RTT).
        let comm_ref = require_comm(comm, "Mistral5 DCP (O, LSE) AllToAll")?;
        ops_comm::all_to_all(
            comm_ref,
            DevicePtr::from_buf(&sc.d_dsa_out_local),
            DeviceMutPtr::from_buf(&sc.d_dsa_out_ag),
            peer_stride_b / 2,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        let comb_desc = OnecatDcpLseCombineDesc {
            out_partials: sc.d_dsa_out_ag.as_ptr(),
            lse_partials: DevicePtr::from_buf_offset(&sc.d_dsa_out_ag, out_chunk_b)
                .as_typed_ptr::<f32>(),
            output: sc.d_dsa_out.as_mut_ptr(),
            peer_stride_bytes: peer_stride_i64,
            num_tokens: args.num_tokens,
            num_q_heads: local_q_heads,
            head_dim,
            num_shards: dcp as i32,
            ..Default::default()
        };
        ops_attn::attn_dcp_lse_combine(&comb_desc, stream)?;
        Ok(DevicePtr::from_buf(&sc.d_dsa_out))
    }
}
