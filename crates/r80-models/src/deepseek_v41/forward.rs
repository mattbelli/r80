// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — ModelRunner implementation for DeepseekV41Rank (prepare, graph capture/replay, forward).

use std::ffi::c_void;
use std::ops::Range;
use std::ptr;

use anyhow::Result;
use r80_ops::mem as ops_mem;
use r80_ops::mhc as ops_mhc;
use r80_ops::mla as ops_mla;
use r80_ops::tensor as ops_tensor;
use r80_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatHcCollapseExpandDesc,
    OnecatMlaDcpInt8AttnDesc, OnecatStream, Session,
};
use r80_plan::AccelerationProfile;

use crate::{
    ForwardOutcome, GraphCaptureDims, LayerCancelPacer, ModelRunner, StepCancelContext, StepInput,
};

use super::DeepseekV41Rank;
use super::layers::LayerStep;
use super::profile::ProfileBucket;
use super::types::{
    DSV41_CAND_SOURCE_LAYER, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES, DSV41_IMAGE_TOKEN_ID,
    DSV41_RMS_EPS,
};

impl DeepseekV41Rank {
    /// Warms up Stage 3's 1-hop TP2/3/4 NVLink/PCIe P2P-LL top1x handle before any CUDA Graph
    /// capture so both standard decode and verify graphs use the lock-free 1-hop top1x fast path.
    pub fn ensure_lm_head_p2p_ll_ready(&self, comm: Option<&Comm>) -> Result<bool> {
        if !self.is_last_stage() || !self.lm_head.is_sharded() || !(2..=4).contains(&self.tp_size) {
            return Ok(false);
        }
        Ok(self.lm_head.ensure_p2p_ll_ready(comm, false)?.is_some())
    }

    /// Returns the in-graph verify token buffer when Stage-3 Verify CUDA Graphs already fused
    /// `local_argmax_fp16 + p2p_ll_top1x` directly into `d_verify_tokens`.
    #[inline]
    pub fn verify_tokens_buf(&self) -> Option<&r80_ops::DeviceBuffer> {
        if self.is_last_stage()
            && self.lm_head.is_sharded()
            && (2..=4).contains(&self.tp_size)
            && self.lm_head.p2p_ll_handle().is_some()
        {
            Some(&self.lm_head.d_verify_tokens)
        } else {
            None
        }
    }

    /// Same as `prepare_graph_replay` but launches CPU/IB-peer Engram row gathering asynchronously
    /// so PP stages overlap Engram fetch with `step_io` H2D and upstream IB recv; caller MUST
    /// invoke `finish_engram_upload(stream)` right before `graph_cache.launch`.
    pub fn prepare_graph_replay_async_engram(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_image_runs.clear();
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, bucket_size, true, stream)?;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            |s| s,
            stream,
        )
    }

    /// Final PP stage: delayed mHC collapse + RMSNorm -> optional row gather -> `lm_head` -> local argmax.
    fn run_final_stage_lm_head(
        &self,
        sess: &Session,
        num_tokens: i32,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        if let Some(indices) = logit_token_indices
            && indices.is_empty()
        {
            return Ok(ptr::null());
        }
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                norm_w_fp16: self.final_norm.as_ptr(),
                out_fp16: self.d_block_out_fp16.as_mut_ptr(),
                num_tokens,
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;

        if self.lm_head.is_sharded() || self.rank == 0 {
            let (lm_input, logit_rows) = self.lm_head.select_lm_input(
                &self.d_block_out_fp16,
                num_tokens,
                num_tokens,
                logit_token_indices,
                false,
                stream,
            )?;
            let used_qpn4 = self.verify_save_c2
                && self
                    .lm_head
                    .project_qpn4_certify_local_argmax(lm_input, logit_rows, stream)?;
            if !used_qpn4 {
                self.lm_head.project_and_local_argmax(
                    sess,
                    lm_input,
                    logit_rows,
                    DeviceMutPtr::from_buf(&self.d_workspace),
                    self.d_workspace.len(),
                    0,
                    4096,
                    stream,
                )?;
            }
            if self.verify_save_c2 {
                let _ = self
                    .lm_head
                    .try_fuse_p2p_ll_verify_top1x(logit_rows, stream)?;
            }
            Ok(self.lm_head.logits_ptr())
        } else {
            Ok(ptr::null())
        }
    }

    /// Materializes exact FP16 full logits into `lm_head.d_logits` from the preserved post-norm
    /// `d_block_out_fp16` hidden states when a Verify step skipped FP16 logits via QPN4-certify
    /// but the request requires non-greedy sampling, penalties, bitmasks, or logprobs.
    pub fn materialize_verify_logits_fp16(
        &self,
        sess: &Session,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_last_stage()
            && (self.lm_head.is_sharded() || self.rank == 0)
            && self.lm_head.has_qpn4_certify()
            && (1..=512).contains(&num_tokens)
        {
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.d_block_out_fp16),
                num_tokens,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                0,
                4096,
                stream,
            )?;
        }
        Ok(())
    }
    /// Returns the local layer index `li > 0` of this stage's Engram layer (Stage 0: `L1` ->
    /// `Some(1)`, Stage 1: `L14` -> `Some(3)`), enabling split CUDA Graph capture `[0..li)` and
    /// `[li..end)` so Engram IB peer RTT overlaps 100% behind prior layers' GPU compute.
    #[inline]
    pub fn engram_split_layer_idx(&self) -> Option<usize> {
        self.layers
            .iter()
            .position(|l| l.engram.is_some())
            .filter(|&li| li > 0)
    }

    /// Executes a contiguous local layer slice `[start_li..end_li)` with optional stage ingress
    /// and egress, enabling split CUDA Graph capture around Layer-1 Engram without duplicating
    /// forward logic.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_layer_range(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        start_li: usize,
        end_li: usize,
        run_ingress: bool,
        run_egress: bool,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        self.run_layer_range(
            sess,
            comm,
            dims,
            logit_token_indices,
            start_li..end_li,
            (run_ingress, run_egress),
            false,
            cancel,
            stream,
        )
    }

    /// Reads a prompt chunk without the layers from `stop` on, for chunks so far in front of the next boundary that
    /// nobody looks at the windows of these layers (see `LateLayers`). There is no output. Layer `stop - 1` only
    /// writes its context, its experts have no reader either.
    pub fn forward_prompt_until(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        stop: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        anyhow::ensure!(
            self.is_first_stage() && self.is_last_stage() && stop > DSV41_CAND_SOURCE_LAYER,
            "a prompt chunk cannot stop before layer {stop} here"
        );
        self.run_layer_range(
            sess,
            comm,
            dims,
            None,
            0..stop,
            (true, false),
            true,
            None,
            stream,
        )?;
        Ok(())
    }

    /// `ends`: whether the slice starts with the stage ingress and ends with its egress.
    #[allow(clippy::too_many_arguments)]
    fn run_layer_range(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        layers: Range<usize>,
        ends: (bool, bool),
        stops_early: bool,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let (run_ingress, run_egress) = ends;
        let GraphCaptureDims {
            num_tokens,
            max_blocks_per_seq,
            ..
        } = dims;
        // Cooperative abort is enabled ONLY for single-stage runs (never breaks PP stage lockstep).
        let single_stage = self.is_first_stage() && self.is_last_stage();
        let mut pacer = LayerCancelPacer::new(single_stage.then_some(cancel).flatten(), num_tokens);
        let hidden_fp32_bytes =
            (num_tokens as usize) * (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        let pre_bytes = (num_tokens as usize) * 4 * 4;

        // 1. Stage ingress: Stage 0 embeds into FP32 4-stream mHC + pre=[1,0,0,0];
        //    Stages > 0 unpack upstream PP transfer + ingest mirrored KV/index rows.
        if run_ingress && let Some(p) = &self.layer_profiler {
            p.begin_step(num_tokens);
        }
        if run_ingress {
            let t_ing = self.layer_profiler.as_ref().and_then(|p| p.mark(stream));
            if self.is_first_stage() {
                ops_tensor::embedding_lookup_fp16(
                    DevicePtr::from_buf(&self.step_io.d_token_ids),
                    self.embed.rows,
                    DeviceMutPtr::from_buf(&self.d_block_in),
                    num_tokens,
                    self.hidden_size,
                    self.embed.words,
                    stream,
                )?;
                if let Some(dv) = self.dsv41_vision.as_mut() {
                    let staged = self.step_io.take_staged_vision_inputs();
                    if !staged.is_empty() {
                        let work: Vec<r80_vision::deepseek_vit::DeepseekV41VisionWork<'_>> = staged
                            .iter()
                            .map(|vi| r80_vision::deepseek_vit::DeepseekV41VisionWork {
                                image: &vi.image,
                                content_hash: vi.content_hash,
                                step_token_positions: &vi.step_token_positions,
                            })
                            .collect();
                        // Nothing uses the layers' buffers before the residual streams start.
                        let idle = [&self.d_hidden_fp32, &self.d_moe_workspace];
                        dv.encode_and_scatter(
                            sess,
                            &work,
                            &idle,
                            DeviceMutPtr::from_buf(&self.d_block_in),
                            num_tokens,
                            stream,
                        )?;
                    }
                } else {
                    self.step_io.encode_and_scatter_vision(
                        sess,
                        DeviceMutPtr::from_buf(&self.d_block_in),
                        num_tokens,
                        stream,
                    )?;
                }
                ops_mhc::hc_init_fp32(
                    DevicePtr::from_buf(&self.d_block_in),
                    DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                    DeviceMutPtr::from_buf(&self.d_pre_a),
                    num_tokens,
                    self.hidden_size,
                    stream,
                )?;
            } else {
                self.unpack_pp_ingress(
                    comm,
                    num_tokens,
                    max_blocks_per_seq,
                    hidden_fp32_bytes,
                    pre_bytes,
                    stream,
                )?;
            }
            if let Some(p) = &self.layer_profiler {
                p.record_span(ProfileBucket::Ingress, t_ing, stream);
            }
        }

        // `d_pre_a` holds the delayed pre-mix entering each layer (initially [1,0,0,0] or received).
        let num_layers = self.layers.len();
        let slice_end = layers.end.min(num_layers);
        let slice_start = layers.start.min(slice_end);
        let step = LayerStep {
            sess,
            comm,
            dims,
            end_layer: slice_end,
            stops_early,
            stream,
        };
        let halves = self.runs_in_halves(num_tokens);
        let all_at_once = run_ingress && (run_egress || stops_early) && cancel.is_none();
        anyhow::ensure!(
            if halves {
                all_at_once
            } else {
                self.halves.fits(num_tokens)
            },
            "a step of {num_tokens} rows can only run in halves and with all layers at once"
        );
        if halves {
            self.forward_layers_in_halves(&step)?;
        }
        let mut blocks_listed = false;
        let one_by_one = if halves { 0..0 } else { slice_start..slice_end };
        for li in one_by_one {
            if pacer.before_layer(li)? {
                for ch in &self.engram_channels {
                    if let Ok(mut guard) = ch.pending.lock() {
                        let _ = guard.take();
                    }
                }
                self.mix_beside.join(stream)?;
                return Ok(ForwardOutcome::Aborted);
            }
            self.run_attention_part(li, &step, li > slice_start, &mut blocks_listed)?;
            if step.ends_after_attention(li) {
                break;
            }
            let fuse_sum = self.can_fuse_ll_ar_mhc(comm, num_tokens);
            if !fuse_sum {
                self.sum_attention(comm, num_tokens, stream)?;
            }
            self.run_experts_part(li, &step, !fuse_sum)?;
            let close_sums = self.close_sums_experts(li, &step);
            let out_fp32 =
                close_sums || self.sum_experts(comm, &self.layers[li].moe, num_tokens, stream)?;
            self.close_layer(li, &step, out_fp32, !close_sums)?;
            pacer.after_layer(li, stream)?;
        }
        self.mix_beside.join(stream)?;
        if !run_egress {
            if stops_early && let Some(p) = &self.layer_profiler {
                p.end_step(num_tokens);
            }
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }
        if pacer.check_before_head(num_layers) {
            for ch in &self.engram_channels {
                if let Ok(mut guard) = ch.pending.lock() {
                    let _ = guard.take();
                }
            }
            return Ok(ForwardOutcome::Aborted);
        }

        // 2. Stage egress: non-last PP stage packs boundary payload into `d_pp_send` (rank 0 sends).
        if !self.is_last_stage() {
            self.pack_pp_egress(num_tokens, hidden_fp32_bytes, pre_bytes, stream)?;
            if let Some(p) = &self.layer_profiler {
                p.end_step(num_tokens);
            }
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }

        // 3. Last PP stage: exact delayed collapse_hc(hidden, pre, norm.weight) -> lm_head.
        let t_lm = self.layer_profiler.as_ref().and_then(|p| p.mark(stream));
        let out_ptr =
            self.run_final_stage_lm_head(sess, num_tokens, logit_token_indices, stream)?;
        if let Some(p) = &self.layer_profiler {
            p.record_span(ProfileBucket::LmHead, t_lm, stream);
            p.end_step(num_tokens);
        }
        Ok(ForwardOutcome::Completed(out_ptr))
    }

    #[inline]
    pub fn lm_head_max_full_logit_rows(&self) -> usize {
        self.lm_head.max_full_logit_rows()
    }

    pub fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head
            .gather_full_logits_range(comm, row_start, num_rows, stream)
    }
}

impl ModelRunner for DeepseekV41Rank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.set_profile_capturing(false);
        self.step_io.validate_step(input)?;
        self.step_image_runs.clear();
        if !input.is_pure_decode && input.token_ids.contains(&DSV41_IMAGE_TOKEN_ID) {
            let mut run_start = 0i32;
            let mut run_img = input.token_ids[0] == DSV41_IMAGE_TOKEN_ID;
            for (i, &tid) in input.token_ids.iter().enumerate().skip(1) {
                let is_img = tid == DSV41_IMAGE_TOKEN_ID;
                if is_img != run_img {
                    self.step_image_runs
                        .push((run_start, (i as i32) - run_start, run_img));
                    run_start = i as i32;
                    run_img = is_img;
                }
            }
            self.step_image_runs.push((
                run_start,
                (input.token_ids.len() as i32) - run_start,
                run_img,
            ));
        }
        if self.is_first_stage() {
            self.step_io
                .stage_vision_inputs(input.is_pure_decode, &input.vision_inputs);
        }
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        // Overlap CPU Engram pread with Layer 0 GPU compute during eager prefill (M > 32)!
        let async_engram = input.num_tokens > 32;
        self.prepare_engram_rows(input, input.num_tokens as usize, async_engram, stream)?;
        self.stage_halves(input, stream)?;
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.set_profile_capturing(true);
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        for channel in &self.engram_channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&channel.raw),
                0,
                bucket_size * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                stream,
            )?;
        }
        Ok(dims)
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.set_profile_capturing(false);
        self.step_image_runs.clear();
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, bucket_size, false, stream)?;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            |s| s,
            stream,
        )
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self.forward_prepared_cancelable(
            sess,
            comm,
            dims,
            logit_token_indices,
            None,
            stream,
        )? {
            ForwardOutcome::Completed(ptr) => Ok(ptr),
            ForwardOutcome::Aborted => Ok(ptr::null()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let num_layers = self.layers.len();
        self.forward_prepared_layer_range(
            sess,
            comm,
            dims,
            logit_token_indices,
            0,
            num_layers,
            true,
            true,
            cancel,
            stream,
        )
    }

    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_typed(out_token_ids),
            false,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    fn usable_kv_blocks(&self) -> usize {
        self.usable_kv_blocks
    }

    fn usable_gdn_slots(&self) -> usize {
        self.step_io.max_batch
    }

    fn num_gdn_prefix_slots(&self) -> usize {
        self.num_prefix_slots
    }

    fn gdn_prefix_slot_start(&self) -> i32 {
        self.prefix_slot_start
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_prefix_state_slots(copies, stream)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_prefix_state_slots(copies, stream)
    }

    fn kv_host_bytes_per_block(&self) -> usize {
        self.host_bytes_per_block()
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.save_block(block_id, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.load_block(src_host_buf, block_id, dma_stream, done_event)
    }

    fn gdn_host_bytes_per_slot(&self) -> usize {
        self.host_bytes_per_snapshot()
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.save_snapshot(slot, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_gdn_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.load_snapshot(src_host_buf, slot, dma_stream, done_event)
    }

    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    fn has_vision_tower(&self) -> bool {
        self.dsv41_vision.is_some() || self.step_io.vision_bridge.is_some()
    }

    fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = self.ensure_lm_head_p2p_ll_ready(comm)?;
        if self.dcp_size == 4
            && let Some(tp_comm) = comm
            && tp_comm.has_nvlink_p2p()
        {
            for out_ptr in [
                self.d_dcp_o_lse_recv.as_mut_ptr(),
                self.d_workspace.as_mut_ptr(),
            ] {
                if !out_ptr.is_null() {
                    ops_mla::attn_mla_dcp_int8_p2p(
                        sess,
                        tp_comm,
                        &OnecatMlaDcpInt8AttnDesc {
                            q_fp16: self.d_q_full.as_ptr(),
                            out_local_fp16: out_ptr,
                            num_tokens: 0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }
}
