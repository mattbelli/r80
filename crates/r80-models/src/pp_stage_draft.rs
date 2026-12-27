// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The parts of `PpStageRunner` that check drafts and make new ones: DSpark5 and C2 on
// DeepSeek-V4.1, DFlash2 on GLM-5.4, nothing on Mistral 5.

use std::path::Path;
use std::sync::Barrier;

use anyhow::{Result, bail};
use r80_ops::{Comm, DeviceBuffer, DeviceMutPtr, Event, OnecatStream, Session};

use crate::blocks::dflash2::Anchor;
use crate::blocks::{DraftTicket, Drafts, Draw};
use crate::{GraphCaptureDims, PpStageRunner, StepInput};

impl PpStageRunner {
    /// Whether the GPUs of this stage can draw the words of verify rows themselves.
    pub fn can_draw_words(&self) -> bool {
        match self {
            Self::DeepseekV41(r) => r.can_draw_words(),
            Self::Mistral5(_) => false,
            Self::GlmLoop(r) => r.can_draw_words(),
        }
    }

    /// How each sequence draws its words on the GPUs. Call before the step's forward pass is
    /// launched.
    pub fn set_gpu_draws(&mut self, draws: &[Draw], stream: OnecatStream) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.set_gpu_draws(draws, stream),
            Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(r) => r.set_gpu_draws(draws, stream),
        }
    }

    /// Draws the word of every verify row as `set_gpu_draws` said.
    pub fn draw_verify_tokens(
        &self,
        comm: Option<&Comm>,
        verify_k: usize,
        num_rows: usize,
        out_token_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => {
                r.draw_verify_tokens(comm, verify_k, num_rows, out_token_ids, stream)
            }
            Self::Mistral5(_) => bail!("Mistral 5 has no GPU draws for verify rows"),
            Self::GlmLoop(r) => {
                r.draw_verify_tokens(comm, verify_k, num_rows, out_token_ids, stream)
            }
        }
    }

    pub fn load_dspark(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        dspark_dir: &Path,
        loader_threads: usize,
    ) -> Result<bool> {
        match self {
            Self::DeepseekV41(r) => r.load_dspark(sess, tp_comm, dspark_dir, loader_threads),
            Self::Mistral5(_) => Ok(false),
            Self::GlmLoop(r) => Ok(r.has_drafter()),
        }
    }

    pub fn capture_dspark_draft_graphs(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        buckets: &[usize],
        tp_barrier: Option<&Barrier>,
        stream: OnecatStream,
    ) -> Result<Vec<usize>> {
        match self {
            Self::DeepseekV41(r) => {
                r.capture_dspark_draft_graphs(sess, tp_comm, buckets, tp_barrier, stream)
            }
            Self::Mistral5(_) => Ok(Vec::new()),
            Self::GlmLoop(r) => r.capture_draft_graphs(sess, tp_comm, buckets, tp_barrier, stream),
        }
    }

    pub fn prepare_verify_capture(
        &mut self,
        sess: &Session,
        batch_size: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        match self {
            Self::DeepseekV41(r) => r.prepare_verify_capture(sess, batch_size, verify_k, stream),
            Self::Mistral5(_) => bail!("verify graph capture is unsupported on Mistral5 PP"),
            Self::GlmLoop(r) => r.prepare_verify_capture(batch_size, verify_k, stream),
        }
    }

    pub fn end_verify_capture(&mut self) {
        match self {
            Self::DeepseekV41(r) => r.end_verify_capture(),
            Self::Mistral5(_) => {}
            Self::GlmLoop(r) => r.set_verifying(false),
        }
    }

    pub fn prepare_verify_replay_async_engram(
        &mut self,
        sess: &Session,
        input: &StepInput,
        verify_batch: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => {
                r.prepare_verify_replay_async_engram(sess, input, verify_batch, verify_k, stream)
            }
            Self::Mistral5(_) => bail!("DSpark5 verify replay is unsupported on Mistral5 PP"),
            Self::GlmLoop(r) => r.prepare_verify_replay(input, verify_batch, verify_k, stream),
        }
    }

    pub fn set_verify_save_c2(&mut self, enabled: bool) {
        match self {
            Self::DeepseekV41(r) => r.set_verify_save_c2(enabled),
            Self::Mistral5(_) => {}
            Self::GlmLoop(r) => r.set_verifying(enabled),
        }
    }

    pub fn commit_verify_accept(
        &mut self,
        slots: &[i32],
        accept_idx: &[i32],
        verify_k: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.commit_verify_accept(slots, accept_idx, verify_k, stream),
            Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(_) => Ok(()),
        }
    }

    pub fn snapshot_verify_c2_by_slot(
        &self,
        state_slots: &[i32],
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.snapshot_verify_c2_by_slot(state_slots, verify_k, stream),
            Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(_) => Ok(()),
        }
    }

    pub fn verify_tokens_buf(&self) -> Option<&DeviceBuffer> {
        match self {
            Self::DeepseekV41(r) => r.verify_tokens_buf(),
            Self::Mistral5(_) => None,
            Self::GlmLoop(r) => r.verify_tokens_buf(),
        }
    }

    pub fn materialize_verify_logits_fp16(
        &self,
        sess: &Session,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.materialize_verify_logits_fp16(sess, num_rows, stream),
            Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(r) => r.materialize_verify_logits_fp16(sess, num_rows, stream),
        }
    }

    pub fn dspark_set_direct_aux_capture(&mut self, num_tokens: i32) {
        if let Self::DeepseekV41(r) = self {
            r.dspark_set_direct_aux_capture(num_tokens);
        }
    }

    pub fn dspark_clear_aux_capture(&mut self) {
        if let Self::DeepseekV41(r) = self {
            r.dspark_clear_aux_capture();
        }
    }

    pub fn dspark_prepare_prefill_aux(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        match self {
            Self::DeepseekV41(r) => r.dspark_prepare_prefill_aux(input, stream),
            Self::Mistral5(_) => Ok((Vec::new(), Vec::new())),
            Self::GlmLoop(_) => Ok((Vec::new(), Vec::new())),
        }
    }

    pub fn dspark_stage_verify_ctx_meta(
        &mut self,
        input: &StepInput,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        match self {
            Self::DeepseekV41(r) => r.dspark_stage_verify_ctx_meta(input, verify_k, stream),
            Self::Mistral5(_) => Ok(0),
            Self::GlmLoop(_) => Ok(0),
        }
    }

    pub fn dspark_wait_prev_vtoks_d2h(&mut self, stream: OnecatStream) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.dspark_wait_prev_vtoks_d2h(stream),
            Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(r) => r.wait_verified_read(stream),
        }
    }

    pub fn dspark_record_verify_done(&self, stream: OnecatStream) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.dspark_record_verify_done(stream),
            Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(r) => r.record_verify_done(stream),
        }
    }

    pub fn dspark_launch_staged_ctx_commit(
        &self,
        sess: &Session,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.dspark_launch_staged_ctx_commit(sess, count, stream),
            Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(_) => Ok(()),
        }
    }

    pub fn dspark_commit_context_kv(
        &mut self,
        sess: &Session,
        ctx_slots: &[i32],
        ctx_positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => {
                r.dspark_commit_context_kv(sess, ctx_slots, ctx_positions, stream)
            }
            Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(_) => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dspark_enqueue_draft_5_gpu_greedy(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        vtoks_external: Option<&DeviceBuffer>,
        actual_b: usize,
        verify_k: usize,
        draft_steps: usize,
        stream: OnecatStream,
    ) -> Result<Option<DraftTicket>> {
        match self {
            Self::DeepseekV41(r) => r.dspark_enqueue_draft_5_gpu_greedy(
                sess,
                tp_comm,
                vtoks_external,
                actual_b,
                verify_k,
                draft_steps,
                stream,
            ),
            Self::Mistral5(_) => Ok(None),
            // Always the full width: a shorter pass would save next to nothing.
            Self::GlmLoop(r) => {
                r.draft_after_verify(sess, tp_comm, vtoks_external, actual_b, verify_k, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dspark_enqueue_draft_5(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        draft_steps: usize,
        stream: OnecatStream,
        ev_meta_done: Option<&Event>,
    ) -> Result<Option<DraftTicket>> {
        match self {
            Self::DeepseekV41(r) => r.dspark_enqueue_draft_5(
                sess,
                tp_comm,
                anchor_tokens,
                anchor_positions,
                state_slots,
                draft_steps,
                stream,
                ev_meta_done,
            ),
            Self::Mistral5(_) => Ok(None),
            Self::GlmLoop(r) => {
                let anchors = Anchor::list(anchor_tokens, anchor_positions, state_slots);
                r.draft_from(sess, tp_comm, &anchors, ev_meta_done, stream)
            }
        }
    }

    pub fn dspark_draft_5(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<Drafts> {
        match self {
            Self::DeepseekV41(r) => r.dspark_draft_5(
                sess,
                tp_comm,
                anchor_tokens,
                anchor_positions,
                state_slots,
                stream,
            ),
            Self::Mistral5(_) => Ok(Drafts::default()),
            Self::GlmLoop(r) => {
                let anchors = Anchor::list(anchor_tokens, anchor_positions, state_slots);
                r.draft_now(sess, tp_comm, &anchors, stream)
            }
        }
    }
}
