// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 forward pass of one stage: 26 layers, 28 looped ones twice, 24 more.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Context, Result, ensure};
use r80_ops::comm as ops_comm;
use r80_ops::mem as ops_mem;
use r80_ops::mla_sparse as ops_sparse;
use r80_ops::norm_hc as ops_norm;
use r80_ops::tensor as ops_tensor;
use r80_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommRmsNormDesc, OnecatResidualGateDesc,
    OnecatRmsNormDesc, OnecatStream, Session,
};
use r80_plan::AccelerationProfile;

use crate::blocks::{all_reduce_fp16, require_comm};
use crate::{
    ForwardOutcome, GraphCaptureDims, LayerCancelPacer, ModelRunner, StepCancelContext, StepInput,
};

use super::GlmLoopRank;
use super::attention::Shared;
use super::schedule::Pass;
use super::tiers::RowTiers;

/// `torch.nn.functional.rms_norm` without `eps` takes the FP32 machine epsilon for every dtype.
const LOOP_GATE_EPS: f32 = f32::EPSILON;

/// What all parts of one forward pass share. A prompt chunk in halves is two of them.
#[derive(Clone, Copy)]
pub(super) struct Step<'a> {
    pub(super) sess: &'a Session,
    pub(super) comm: Option<&'a Comm>,
    pub(super) dims: GraphCaptureDims,
    pub(super) stream: OnecatStream,
    /// Where its rows start in the buffers of the whole step.
    pub(super) first: usize,
    /// 1 for the second half of a prompt chunk.
    pub(super) half: usize,
    /// It reads rows in CPU RAM through the cache on the card.
    pub(super) cached: bool,
    /// Cards that share each index search.
    pub(super) searchers: usize,
}

impl GlmLoopRank {
    /// All rows of a step.
    pub(super) fn whole_step<'a>(
        &self,
        sess: &'a Session,
        comm: Option<&'a Comm>,
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Step<'a> {
        Step {
            sess,
            comm,
            dims,
            stream,
            first: 0,
            half: 0,
            cached: self.reads_through_cache(&dims),
            searchers: comm.map_or(1, |_| self.searchers(&dims)),
        }
    }

    pub(super) fn token_to_seq(&self, first: usize) -> *const i32 {
        DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, first * 4).as_typed_ptr::<i32>()
    }

    pub(super) fn positions(&self, first: usize) -> *const i32 {
        DevicePtr::from_buf_offset(&self.step_io.d_positions, first * 4).as_typed_ptr::<i32>()
    }

    pub(super) fn angles(&self, step: &Step<'_>) -> *const f32 {
        let at = step.first * self.dims.rope * 4;
        DevicePtr::from_buf_offset(&self.buf.angles, at).as_typed_ptr::<f32>()
    }

    /// The rows of `step` in a buffer with the hidden state of all tokens.
    fn rows_in(&self, buf: &DeviceBuffer, step: &Step<'_>) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(buf, step.first * self.dims.hidden * 2)
    }

    fn row_bytes(&self, step: &Step<'_>) -> usize {
        step.dims.num_tokens as usize * self.dims.hidden * 2
    }

    fn copy_rows(&self, to: &DeviceBuffer, from: &DeviceBuffer, step: &Step<'_>) -> Result<()> {
        ops_mem::memcpy_d2d_async(
            self.rows_in(to, step),
            self.rows_in(from, step).into(),
            self.row_bytes(step),
            step.stream,
        )
    }

    /// The residual stream, normed for the next block, in `out`.
    pub(super) fn norm_residual(
        &self,
        weight: DevicePtr,
        out: &DeviceBuffer,
        step: &Step<'_>,
    ) -> Result<()> {
        let desc = OnecatRmsNormDesc {
            input: self.rows_in(&self.buf.residual, step).as_mut_ptr(),
            weight: weight.as_ptr(),
            output: self.rows_in(out, step).as_mut_ptr(),
            num_tokens: step.dims.num_tokens,
            hidden_size: self.dims.hidden as i32,
            eps: self.dims.rms_eps,
            ..Default::default()
        };
        ops_norm::rms_norm_fp16(&desc, step.stream)
    }

    /// Sums a block's output over the ranks, adds it to the residual stream and leaves the stream,
    /// normed for the next block, in `out`. Every rank needs the whole stream: the loop, the link
    /// and the drafter read it. Sums that leave a rank only its share of the rows do not fit here.
    fn close_block(&self, out: &DeviceBuffer, next_norm: DevicePtr, step: &Step<'_>) -> Result<()> {
        let (hidden, residual) = (
            self.rows_in(out, step),
            self.rows_in(&self.buf.residual, step),
        );
        let hidden_size = self.dims.hidden as i32;
        if self.tp_size > 1 {
            let comm = require_comm(step.comm, "GLM-5.4 block output")?;
            let sum_of = |first: usize, rows: usize| OnecatCommRmsNormDesc {
                hidden_inout: hidden.byte_add(first * self.dims.hidden * 2).as_mut_ptr(),
                residual_inout: residual.byte_add(first * self.dims.hidden * 2).as_mut_ptr(),
                norm_weight: next_norm.as_ptr(),
                num_tokens: rows as i32,
                hidden_size,
                eps: self.dims.rms_eps,
                ..Default::default()
            };
            if self.sums_in_8_bits {
                for first in (0..step.rows()).step_by(self.rows_per_sum) {
                    let desc = sum_of(first, self.rows_per_sum.min(step.rows() - first));
                    ops_comm::all_reduce_rms_norm_q8(comm, &desc, step.stream)?;
                }
                return Ok(());
            }
            let desc = sum_of(0, step.rows());
            if self.tp_size == 2 {
                return ops_comm::all_reduce_rms_norm_fp16(comm, &desc, step.stream);
            }
            let numbers = self.row_bytes(step) / 2;
            all_reduce_fp16(comm, self.tp_size, hidden, numbers, step.stream)?;
        }
        let desc = OnecatRmsNormDesc {
            hidden_inout: hidden.as_mut_ptr(),
            residual_inout: residual.as_mut_ptr(),
            weight: next_norm.as_ptr(),
            num_tokens: step.dims.num_tokens,
            hidden_size,
            eps: self.dims.rms_eps,
            ..Default::default()
        };
        ops_norm::fused_add_rms_norm_fp16(&desc, step.stream)
    }

    /// Mixes the input of the cycle that ends with pass `i` back into its output.
    pub(super) fn close_cycle(&self, i: usize, step: &Step<'_>) -> Result<()> {
        let cycle = self.schedule.passes[i].cycle;
        let gate = self
            .gates
            .get(cycle)
            .with_context(|| format!("no gate for cycle {cycle} of the loop"))?;
        let desc = OnecatResidualGateDesc {
            base_fp16: self.rows_in(&self.buf.cycle_input, step).as_mut_ptr(),
            weight_fp32: gate.weight.as_typed_ptr::<f32>(),
            bias_fp32: gate.bias.as_typed_ptr::<f32>(),
            h_inout_fp16: self.rows_in(&self.buf.residual, step).as_mut_ptr(),
            num_tokens: step.dims.num_tokens,
            hidden_size: self.dims.hidden as i32,
            norm_eps: LOOP_GATE_EPS,
        };
        ops_sparse::residual_gate_fp16(&desc, step.stream)?;
        self.norm_residual(self.norm_after(i), &self.buf.attn_in, step)
    }

    /// Fills the residual stream: words and pictures on the first stage, the stage before it on the others.
    /// `attn_in` then holds it normed for the first pass.
    pub(super) fn open_stage(&mut self, step: &Step<'_>) -> Result<()> {
        let (tokens, stream) = (step.dims.num_tokens, step.stream);
        self.bring_rows(None, step)?;
        self.turn_pairs(step)?;
        match &self.embed {
            Some((table, words)) => ops_tensor::embedding_lookup_fp16(
                DevicePtr::from_buf(&self.step_io.d_token_ids),
                table.device_ptr(),
                DeviceMutPtr::from_buf(&self.buf.residual),
                tokens,
                self.dims.hidden as i32,
                *words,
                stream,
            ),
            None => self
                .link
                .load(&self.buf.residual, step.comm, tokens, stream),
        }?;
        self.place_pictures(step)?;
        let first = &self.layers[self.schedule.passes[0].layer];
        self.norm_residual(first.attn_norm, &self.buf.attn_in, step)
    }

    /// The norm of the block that follows pass `i`. Behind the last pass of a stage that hands on
    /// its residual stream any will do, as nobody reads the result.
    fn norm_after(&self, i: usize) -> DevicePtr {
        let own = &self.layers[self.schedule.passes[i].layer];
        match self.schedule.passes.get(i + 1) {
            Some(next) => self.layers[next.layer].attn_norm,
            None => self.final_norm.unwrap_or(own.attn_norm),
        }
    }

    fn check_piece(&self, step: &Step<'_>) -> Result<()> {
        let (rows, most) = (step.rows(), self.buf.piece_rows);
        ensure!(
            rows <= most,
            "{rows} rows at once, there is room for {most}"
        );
        Ok(())
    }

    /// The first part of the attention of pass `i`: rows for the context, queries and the index search.
    fn search_for_rows(&self, i: usize, shared: &mut Shared, step: &Step<'_>) -> Result<()> {
        self.check_piece(step)?;
        let (b, pass) = (&self.buf, &self.schedule.passes[i]);
        if pass.opens_cycle {
            self.copy_rows(&b.cycle_input, &b.residual, step)?;
        }
        let input = self.rows_in(&b.attn_in, step).into();
        self.search_context(pass, input, step, shared)
    }

    /// The second part: this rank's share of the output, in `ffn_in`.
    fn read_rows(&self, i: usize, shared: &mut Shared, step: &Step<'_>) -> Result<()> {
        let output = self.rows_in(&self.buf.ffn_in, step);
        self.read_context(&self.schedule.passes[i], output, step, shared)
    }

    fn end_attention(&self, i: usize, step: &Step<'_>) -> Result<()> {
        let layer = &self.layers[self.schedule.passes[i].layer];
        self.close_block(&self.buf.ffn_in, layer.ffn_norm, step)
    }

    /// The feed-forward block of pass `i`: this rank's part of its output, in `attn_in`.
    fn feed_rows(&self, i: usize, step: &Step<'_>) -> Result<()> {
        self.check_piece(step)?;
        let (b, layer) = (&self.buf, &self.layers[self.schedule.passes[i].layer]);
        let (input, output) = (
            self.rows_in(&b.ffn_in, step),
            self.rows_in(&b.attn_in, step),
        );
        self.feed_forward(layer, input.into(), output, step)
    }

    fn end_feed_forward(&self, i: usize, step: &Step<'_>) -> Result<()> {
        self.close_block(&self.buf.attn_in, self.norm_after(i), step)
    }

    /// Attention of pass `i`, added to the residual stream. `ffn_in` then holds the stream normed.
    pub(super) fn attention_block(
        &self,
        i: usize,
        shared: &mut Shared,
        step: &Step<'_>,
    ) -> Result<()> {
        self.await_rows(i, step)?;
        self.begin_block();
        self.search_for_rows(i, shared, step)?;
        let pass = &self.schedule.passes[i];
        if self.shares_picks(pass, step) {
            self.exchange_picks(pass, step)?;
        }
        self.read_rows(i, shared, step)?;
        self.bring_rows(Some(i), step)?;
        self.end_attention(i, step)
    }

    /// The feed-forward block of pass `i`, added to the residual stream. `attn_in` then holds the
    /// stream normed for what follows.
    pub(super) fn ffn_block(&self, i: usize, step: &Step<'_>) -> Result<()> {
        self.begin_block();
        self.feed_rows(i, step)?;
        self.end_feed_forward(i, step)
    }

    /// What reads or changes the residual stream between pass `i` and the next one.
    fn after_pass(&self, i: usize, step: &Step<'_>) -> Result<()> {
        if self.schedule.passes[i].closes_cycle {
            self.close_cycle(i, step)?;
        }
        let Some(drafter) = &self.drafter else {
            return Ok(());
        };
        let rows = self.rows_in(&self.buf.residual, step).into();
        let pass = self.schedule.passes_before + i;
        drafter.tap(pass, rows, step.first, step.dims.num_tokens, step.stream)
    }

    /// All passes of a step. False if somebody cancelled it.
    fn run_passes(&self, step: &Step<'_>, pacer: &mut LayerCancelPacer<'_>) -> Result<bool> {
        // Two halves would push each other's rows out of the cache.
        if step.rows() > self.whole_rows && !step.cached {
            return self.run_in_halves(step, pacer);
        }
        let mut shared = Shared::default();
        for i in 0..self.schedule.passes.len() {
            if pacer.before_layer(i)? {
                return Ok(false);
            }
            self.attention_block(i, &mut shared, step)?;
            self.ffn_block(i, step)?;
            self.after_pass(i, step)?;
            pacer.after_layer(i, step.stream)?;
        }
        Ok(true)
    }

    /// The same with one half of the rows a block ahead of the other: each computes while the cards sum
    /// the last block of the other. Where the experts take all rows at once, their first half's sum has to be waited
    /// for, and so has the second one's of attention.
    fn run_in_halves(&self, step: &Step<'_>, pacer: &mut LayerCancelPacer<'_>) -> Result<bool> {
        let (parts, passes) = (step.halves(), self.schedule.passes.len());
        let experts_at_once = step.rows() <= self.expert_rows;
        let mut shared = [Shared::default(), Shared::default()];
        for i in 0..passes {
            if pacer.before_layer(i)? {
                return Ok(false);
            }
            self.await_rows(i, step)?;
            let pass = &self.schedule.passes[i];
            let exchanges = self.shares_picks(pass, step);
            self.begin_block();
            for (half, part) in parts.iter().enumerate() {
                if i > 0 {
                    self.side.join(half, step.stream)?;
                    self.after_pass(i - 1, part)?;
                }
                self.search_for_rows(i, &mut shared[half], part)?;
                if exchanges {
                    self.side
                        .run(half, part, |part| self.exchange_picks(pass, part))?;
                } else {
                    self.read_rows(i, &mut shared[half], part)?;
                    self.side
                        .run(half, part, |part| self.end_attention(i, part))?;
                }
            }
            for (half, part) in parts.iter().enumerate().filter(|_| exchanges) {
                self.side.join(half, step.stream)?;
                self.read_rows(i, &mut shared[half], part)?;
                self.side
                    .run(half, part, |part| self.end_attention(i, part))?;
            }
            self.bring_rows(Some(i), step)?;
            self.begin_block();
            if experts_at_once {
                self.side.join(0, step.stream)?;
                self.side.join(1, step.stream)?;
                self.feed_rows(i, step)?;
            }
            for (half, part) in parts.iter().enumerate() {
                if !experts_at_once {
                    self.side.join(half, step.stream)?;
                    self.feed_rows(i, part)?;
                }
                self.side
                    .run(half, part, |part| self.end_feed_forward(i, part))?;
            }
            pacer.after_layer(i, step.stream)?;
        }
        for (half, part) in parts.iter().enumerate() {
            self.side.join(half, step.stream)?;
            self.after_pass(passes - 1, part)?;
        }
        Ok(true)
    }

    /// The rows in CPU RAM, if this step brings those of every layer to the card.
    fn mirrored(&self) -> Option<&RowTiers> {
        self.cache.tiers.as_ref().filter(|t| t.mirrors())
    }

    /// Pass `i` starts when its rows from CPU RAM have come.
    fn await_rows(&self, i: usize, step: &Step<'_>) -> Result<()> {
        let layer = self.schedule.passes[i].layer;
        self.mirrored()
            .map_or(Ok(()), |tiers| tiers.await_rows(layer, step.stream))
    }

    /// Brings the rows in CPU RAM for the pass that uses the same half of the pool as pass `i`, or for the first ones.
    fn bring_rows(&self, i: Option<usize>, step: &Step<'_>) -> Result<()> {
        let Some(tiers) = self.mirrored() else {
            return Ok(());
        };
        let passes = &self.schedule.passes;
        let half = |pass: &Pass| RowTiers::half(pass.layer);
        let bring = |pass: &Pass| tiers.bring(&self.cache.rows[pass.layer], pass.layer);
        match i {
            Some(i) => {
                tiers.release_rows(passes[i].layer, step.stream)?;
                let next = passes[i + 1..].iter().find(|p| half(p) == half(&passes[i]));
                next.map_or(Ok(()), bring)
            }
            None => {
                let other = passes.iter().find(|p| half(p) != half(&passes[0]));
                passes.iter().take(1).chain(other).try_for_each(bring)
            }
        }
    }

    /// Finds the best word of every row without the scores of all others. `false` if this head cannot.
    fn best_words(&self, input: DevicePtr, rows: i32, step: &Step<'_>) -> Result<bool> {
        let (head, scratch) = (&self.lm_head, self.buf.scratch());
        Ok(
            head.try_sm8_local_argmax(step.sess, input, rows, false, scratch, step.stream)?
                || head.project_qpn4_certify_local_argmax(input, rows, step.stream)?,
        )
    }

    fn head(
        &self,
        normed: &DeviceBuffer,
        logit_token_indices: Option<&[i32]>,
        step: &Step<'_>,
    ) -> Result<*const c_void> {
        if logit_token_indices.is_some_and(<[i32]>::is_empty)
            || !(self.lm_head.is_sharded() || self.rank == 0)
        {
            return Ok(ptr::null());
        }
        let (tokens, stream) = (step.dims.num_tokens, step.stream);
        let (input, rows) = self.lm_head.select_lm_input(
            normed,
            tokens,
            tokens,
            logit_token_indices,
            false,
            stream,
        )?;
        let scratch = self.buf.scratch();
        if !(self.verifying && self.best_words(input, rows, step)?) {
            self.lm_head.project_and_local_argmax(
                step.sess,
                input,
                rows,
                DeviceMutPtr::from_buf(scratch),
                scratch.len(),
                0,
                4096,
                stream,
            )?;
        }
        if self.verifying {
            self.lm_head.try_fuse_p2p_ll_verify_top1x(rows, stream)?;
        }
        Ok(self.lm_head.logits_ptr())
    }
}

impl ModelRunner for GlmLoopRank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        ensure!(
            input.vision_inputs.is_empty() || self.pictures.is_some(),
            "the pack has no picture part: pack the model again, together with its `model.visual` tensors"
        );
        self.note_ends(input);
        self.turns.note(input, stream)?;
        self.step_io
            .stage_vision_inputs(input.is_pure_decode, &input.vision_inputs);
        self.prepare_tiers(Some(input), input.num_tokens.max(0) as usize, stream)?;
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.prepare_tiers(None, bucket_size, stream)?;
        self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.cache.dummy_block(),
            self.dims.block_size,
            self.cache.dummy_slot(),
            self.dims.graph_max_kv_len,
            stream,
        )
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.note_ends(input);
        self.turns.note(input, stream)?;
        self.prepare_tiers(None, bucket_size, stream)?;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.cache.dummy_block(),
            self.dims.block_size,
            self.cache.dummy_slot(),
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
            ForwardOutcome::Completed(logits) => Ok(logits),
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
        let step = self.whole_step(sess, comm, dims, stream);
        // Stages run in lockstep, so only a model on one stage can stop halfway.
        let alone = self.is_first_stage() && self.is_last_stage();
        let mut pacer = LayerCancelPacer::new(cancel.filter(|_| alone), dims.num_tokens);
        self.open_stage(&step)?;
        if !self.run_passes(&step, &mut pacer)? {
            return Ok(ForwardOutcome::Aborted);
        }
        if pacer.check_before_head(self.schedule.passes.len()) {
            return Ok(ForwardOutcome::Aborted);
        }
        if !self.is_last_stage() {
            self.link
                .store(&self.buf.residual, dims.num_tokens, stream)?;
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }
        if let Some(drafter) = &self.drafter {
            let scratch = self.buf.scratch();
            drafter.commit(sess, &self.step_io, dims.num_tokens, scratch, stream)?;
        }
        let logits = self.head(&self.buf.attn_in, logit_token_indices, &step)?;
        Ok(ForwardOutcome::Completed(logits))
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
        let out = DeviceMutPtr::from_typed(out_token_ids);
        self.lm_head
            .finish_greedy_argmax(comm, num_rows, out, false, true, false, stream)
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
        self.dims.graph_max_kv_len
    }

    fn has_vision_tower(&self) -> bool {
        self.pictures.is_some()
    }

    fn usable_kv_blocks(&self) -> usize {
        self.cache.usable_blocks
    }

    fn usable_gdn_slots(&self) -> usize {
        self.dims.max_batch
    }

    fn num_gdn_prefix_slots(&self) -> usize {
        self.cache.snapshots
    }

    fn gdn_prefix_slot_start(&self) -> i32 {
        self.cache.first_snapshot()
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_slots(copies, stream)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_slots(copies, stream)
    }

    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    fn warmup_comm(
        &mut self,
        _sess: &Session,
        comm: Option<&Comm>,
        _stream: OnecatStream,
    ) -> Result<()> {
        if self.is_last_stage() && self.lm_head.is_sharded() && (2..=4).contains(&self.tp_size) {
            self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        Ok(())
    }
}
