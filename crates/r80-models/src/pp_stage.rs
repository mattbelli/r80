// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Model-agnostic Pipeline-Parallel Stage Runner (`PpStageRunner`).
// Dispatches `ModelFamily::{DeepseekV41, Mistral5, GlmLoop}` strictly inside `r80-models` so
// `r80-engine` remains 100% free of `ModelFamily::` branching.

use std::ffi::c_void;

use anyhow::{Result, bail};
use r80_ops::{Comm, DeviceMutPtr, OnecatStream, Session};
use r80_plan::{ModelConfig, ModelFamily, SM70ExecutionPlan};
use r80_weights::WeightArena;

use crate::blocks::dflash2::DrafterSource;
use crate::blocks::host_slab::HostTierView;
use crate::deepseek_v41::{DSPARK_VERIFY_K, PP_RING_SLOTS, PdStageKvView, PipelineStageConfig};
use crate::{DeepseekV41Rank, GlmLoopRank, GraphCaptureDims, Mistral5Rank, ModelRunner, StepInput};

/// Pipeline-parallel stage runner supporting DeepSeek-V4.1, Mistral 5 and GLM-5.4.
pub enum PpStageRunner {
    DeepseekV41(Box<DeepseekV41Rank>),
    Mistral5(Box<Mistral5Rank>),
    GlmLoop(Box<GlmLoopRank>),
}

/// Builds the appropriate `PpStageRunner` for `model_cfg.family`. A runner that divides its memory
/// between context and drafter loads the drafter here, the others in `load_dspark`.
pub fn build_pp_stage_runner(
    sess: &Session,
    arena: WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    pp_cfg: Option<PipelineStageConfig>,
    drafter: Option<&DrafterSource<'_>>,
) -> Result<PpStageRunner> {
    match model_cfg.family {
        ModelFamily::DeepseekV41 => Ok(PpStageRunner::DeepseekV41(Box::new(
            DeepseekV41Rank::new_with_pp(sess, arena, model_cfg, plan, rank, pp_cfg)?,
        ))),
        ModelFamily::Mistral5 => Ok(PpStageRunner::Mistral5(Box::new(
            Mistral5Rank::new_with_pp(sess, arena, model_cfg, plan, rank, pp_cfg)?,
        ))),
        ModelFamily::GlmLoop => Ok(PpStageRunner::GlmLoop(Box::new(GlmLoopRank::new_with_pp(
            sess, arena, model_cfg, plan, rank, pp_cfg, drafter,
        )?))),
        other => bail!("multi-node PP stage runner is not supported for {other:?}"),
    }
}

impl PpStageRunner {
    pub fn set_pp_external_io(&mut self, enabled: bool) {
        match self {
            Self::DeepseekV41(r) => r.set_pp_external_io(enabled),
            Self::Mistral5(r) => r.set_pp_external_io(enabled),
            Self::GlmLoop(r) => r.link.external = enabled,
        }
    }

    #[inline]
    pub fn stage_layer_range(&self) -> (usize, usize) {
        match self {
            Self::DeepseekV41(r) => r.stage_layer_range(),
            Self::Mistral5(r) => r.stage_layer_range(),
            Self::GlmLoop(r) => r.stage_layer_range(),
        }
    }

    #[inline]
    pub fn is_first_stage(&self) -> bool {
        match self {
            Self::DeepseekV41(r) => r.is_first_stage(),
            Self::Mistral5(r) => r.is_first_stage(),
            Self::GlmLoop(r) => r.is_first_stage(),
        }
    }

    #[inline]
    pub fn is_last_stage(&self) -> bool {
        match self {
            Self::DeepseekV41(r) => r.is_last_stage(),
            Self::Mistral5(r) => r.is_last_stage(),
            Self::GlmLoop(r) => r.is_last_stage(),
        }
    }

    #[inline]
    pub fn max_batch_cap(&self) -> usize {
        match self {
            Self::DeepseekV41(r) => r.max_batch_cap(),
            Self::Mistral5(r) => r.max_batch_cap(),
            Self::GlmLoop(r) => r.max_batch_cap(),
        }
    }

    #[inline]
    pub fn has_vision_tower(&self) -> bool {
        match self {
            Self::DeepseekV41(r) => r.has_vision_tower(),
            Self::Mistral5(r) => r.has_vision_tower(),
            Self::GlmLoop(r) => r.has_vision_tower(),
        }
    }

    #[inline]
    pub fn supports_dspark_verify(&self) -> bool {
        self.verify_rows() > 1
    }

    /// Words per sequence that the widest verify step checks: the last one accepted and every draft
    /// behind it. The same on all stages, also those without the drafter.
    #[inline]
    pub fn verify_rows(&self) -> usize {
        match self {
            Self::DeepseekV41(_) => DSPARK_VERIFY_K,
            Self::Mistral5(_) => 1,
            Self::GlmLoop(_) => GlmLoopRank::VERIFY_ROWS,
        }
    }

    /// Rows per sequence of wider verify steps, whose drafts are copied from the context.
    #[inline]
    pub fn wide_verify_rows(&self) -> &'static [usize] {
        match self {
            Self::DeepseekV41(_) | Self::Mistral5(_) => &[],
            Self::GlmLoop(_) => &GlmLoopRank::WIDE_ROWS,
        }
    }

    #[inline]
    pub fn has_dspark(&self) -> bool {
        match self {
            Self::DeepseekV41(r) => r.has_dspark(),
            Self::Mistral5(_) => false,
            Self::GlmLoop(r) => r.has_drafter(),
        }
    }

    /// Whether drafts come with how sure the drafter is of them, so that rounds can be cut by it.
    #[inline]
    pub fn says_certainty(&self) -> bool {
        match self {
            Self::DeepseekV41(r) => r.says_certainty(),
            Self::Mistral5(_) => false,
            Self::GlmLoop(r) => r.has_drafter(),
        }
    }

    #[inline]
    pub fn has_stage_engram(&self) -> bool {
        match self {
            Self::DeepseekV41(r) => r.has_stage_engram(),
            Self::Mistral5(_) => false,
            Self::GlmLoop(_) => false,
        }
    }

    /// Whether context rows are all that a step leaves behind. The rows of drafts that did not hold are
    /// overwritten, so such a stage can work on words before it is known whether they are needed.
    #[inline]
    pub fn keeps_only_rows(&self) -> bool {
        match self {
            Self::DeepseekV41(_) => false,
            Self::Mistral5(_) | Self::GlmLoop(_) => true,
        }
    }

    /// Whether [`Self::keep_point`] works, so that a restart point needs no step that ends there.
    #[inline]
    pub fn keeps_points(&self) -> bool {
        match self {
            Self::DeepseekV41(_) | Self::Mistral5(_) => false,
            Self::GlmLoop(_) => true,
        }
    }

    /// Keeps the state of the active slot `slots.0` as it was behind token `end` in the kept slot `slots.1`. The steps
    /// since then may have gone a few blocks further.
    pub fn keep_point(
        &mut self,
        slots: (i32, i32),
        end: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(_) | Self::Mistral5(_) => {
                bail!("this model keeps a state only right behind the step that ends there")
            }
            Self::GlmLoop(r) => r.keep_slot(slots, end, stream),
        }
    }

    #[inline]
    pub fn has_c2_states(&self) -> bool {
        match self {
            Self::DeepseekV41(r) => r.has_c2_states(),
            Self::Mistral5(_) => false,
            Self::GlmLoop(_) => false,
        }
    }

    #[inline]
    pub fn engram_split_layer_idx(&self) -> Option<usize> {
        match self {
            Self::DeepseekV41(r) => r.engram_split_layer_idx(),
            Self::Mistral5(_) => None,
            Self::GlmLoop(_) => None,
        }
    }

    /// What this stage keeps in CPU RAM for later prompts, if it can.
    pub fn host_tier_view(&self) -> Option<HostTierView> {
        match self {
            Self::DeepseekV41(r) => Some(r.host_tier_view()),
            Self::Mistral5(_) => None,
            Self::GlmLoop(r) => Some(r.host_tier_view()),
        }
    }

    /// Snapshots leave for CPU RAM, then others come back, as `(state slot, place in RAM)`. The
    /// copies themselves follow; this is for what the runner knows about each of them. `blocks_back`:
    /// blocks of context come back too.
    pub fn note_host_moves(
        &mut self,
        out: &[(usize, usize)],
        back: &[(usize, usize)],
        blocks_back: bool,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(_) | Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(r) => r.note_host_moves(out, back, blocks_back),
        }
    }

    pub fn pd_stage_kv_view(&self) -> Option<PdStageKvView> {
        match self {
            Self::DeepseekV41(r) => Some(r.pd_stage_kv_view()),
            Self::Mistral5(_) => None,
            Self::GlmLoop(_) => None,
        }
    }

    #[inline]
    pub fn pp_recv_bytes_per_token(&self) -> usize {
        match self {
            Self::DeepseekV41(r) => r.pp_recv_bytes_per_token(),
            Self::Mistral5(r) => r.pp_recv_bytes_per_token(),
            Self::GlmLoop(r) => r.link.recv_bytes_per_token(),
        }
    }

    #[inline]
    pub fn pp_send_nbytes(&self, num_tokens: i32) -> usize {
        match self {
            Self::DeepseekV41(r) => r.pp_send_nbytes(num_tokens),
            Self::Mistral5(r) => r.pp_send_nbytes(num_tokens),
            Self::GlmLoop(r) => r.link.send_bytes(num_tokens),
        }
    }

    #[inline]
    pub fn pp_recv_ring_ptrs(&self) -> ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize) {
        match self {
            Self::DeepseekV41(r) => r.pp_recv_ring_ptrs(),
            Self::Mistral5(r) => r.pp_recv_ring_ptrs(),
            Self::GlmLoop(r) => r.link.recv_ring_ptrs(),
        }
    }

    pub fn pp_stage_recv_slot_to_graph(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.pp_stage_recv_slot_to_graph(slot, num_tokens, stream),
            Self::Mistral5(r) => r.pp_stage_recv_slot_to_graph(slot, num_tokens, stream),
            Self::GlmLoop(r) => r.link.recv_slot_to_graph(slot, num_tokens, stream),
        }
    }

    pub fn pp_stage_graph_to_send_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        match self {
            Self::DeepseekV41(r) => r.pp_stage_graph_to_send_slot(slot, num_tokens, stream),
            Self::Mistral5(r) => r.pp_stage_graph_to_send_slot(slot, num_tokens, stream),
            Self::GlmLoop(r) => r.link.graph_to_send_slot(slot, num_tokens, stream),
        }
    }

    pub fn pp_broadcast_recv_tp(
        &mut self,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.pp_broadcast_recv_tp(tp_comm, num_tokens, stream),
            Self::Mistral5(r) => r.pp_broadcast_recv_tp(tp_comm, num_tokens, stream),
            Self::GlmLoop(r) => r.link.broadcast_received(tp_comm, num_tokens, stream),
        }
    }

    pub fn pp_send_ib_rank0_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.pp_send_ib_rank0_slot(slot, num_tokens, stream),
            Self::Mistral5(r) => r.pp_send_ib_rank0_slot(slot, num_tokens, stream),
            Self::GlmLoop(r) => r.link.send_slot(slot, num_tokens, stream),
        }
    }

    pub fn pp_send_after_forward(&mut self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.pp_send_after_forward(num_tokens, stream),
            Self::Mistral5(r) => r.pp_send_after_forward(num_tokens, stream),
            Self::GlmLoop(r) => r.link.send_outgoing(num_tokens, stream),
        }
    }

    // ---- ModelRunner pass-throughs ----
    pub fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.warmup_comm(sess, comm, stream),
            Self::Mistral5(r) => r.warmup_comm(sess, comm, stream),
            Self::GlmLoop(r) => r.warmup_comm(sess, comm, stream),
        }
    }

    pub fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.prepare_step(sess, input, stream),
            Self::Mistral5(r) => r.prepare_step(sess, input, stream),
            Self::GlmLoop(r) => r.prepare_step(sess, input, stream),
        }
    }

    pub fn prepare_graph_capture(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        match self {
            Self::DeepseekV41(r) => r.prepare_graph_capture(sess, bucket_size, stream),
            Self::Mistral5(r) => r.prepare_graph_capture(sess, bucket_size, stream),
            Self::GlmLoop(r) => r.prepare_graph_capture(sess, bucket_size, stream),
        }
    }

    pub fn prepare_graph_replay_async_engram(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => {
                r.prepare_graph_replay_async_engram(sess, input, bucket_size, stream)
            }
            Self::Mistral5(r) => r.prepare_graph_replay(sess, input, bucket_size, stream),
            Self::GlmLoop(r) => r.prepare_graph_replay(sess, input, bucket_size, stream),
        }
    }

    pub fn finish_engram_upload(&self, stream: OnecatStream) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.finish_engram_upload(stream),
            Self::Mistral5(_) => Ok(()),
            Self::GlmLoop(_) => Ok(()),
        }
    }

    pub fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self {
            Self::DeepseekV41(r) => {
                r.forward_prepared(sess, comm, dims, logit_token_indices, stream)
            }
            Self::Mistral5(r) => r.forward_prepared(sess, comm, dims, logit_token_indices, stream),
            Self::GlmLoop(r) => r.forward_prepared(sess, comm, dims, logit_token_indices, stream),
        }
    }

    /// Reads a prompt chunk without the layers from `stop` on (see [`crate::LateLayers`]).
    pub fn forward_prompt_until(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        stop: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.forward_prompt_until(sess, comm, dims, stop, stream),
            Self::Mistral5(_) | Self::GlmLoop(_) => {
                bail!("every layer of this model writes context for all later tokens")
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_layer_range(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        layer_start: usize,
        layer_end: usize,
        run_ingress: bool,
        run_egress: bool,
        cancel: Option<crate::blocks::StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<crate::blocks::ForwardOutcome> {
        match self {
            Self::DeepseekV41(r) => r.forward_prepared_layer_range(
                sess,
                comm,
                dims,
                logit_token_indices,
                layer_start,
                layer_end,
                run_ingress,
                run_egress,
                cancel,
                stream,
            ),
            Self::Mistral5(_) => bail!("Mistral5 PP does not support split-layer Engram capture"),
            Self::GlmLoop(_) => bail!("GLM-5.4 PP does not support split-layer Engram capture"),
        }
    }

    pub fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.greedy_argmax_prepared(comm, num_rows, out_token_ids, stream),
            Self::Mistral5(r) => r.greedy_argmax_prepared(comm, num_rows, out_token_ids, stream),
            Self::GlmLoop(r) => r.greedy_argmax_prepared(comm, num_rows, out_token_ids, stream),
        }
    }

    #[inline]
    pub fn logits_ptr(&self) -> *const c_void {
        match self {
            Self::DeepseekV41(r) => r.logits_ptr(),
            Self::Mistral5(r) => r.logits_ptr(),
            Self::GlmLoop(r) => r.logits_ptr(),
        }
    }

    #[inline]
    pub fn lm_head_is_sharded(&self) -> bool {
        match self {
            Self::DeepseekV41(r) => r.lm_head_is_sharded(),
            Self::Mistral5(r) => r.lm_head_is_sharded(),
            Self::GlmLoop(r) => r.lm_head_is_sharded(),
        }
    }

    #[inline]
    pub fn lm_head_max_full_logit_rows(&self) -> usize {
        match self {
            Self::DeepseekV41(r) => r.lm_head_max_full_logit_rows(),
            Self::Mistral5(r) => r.lm_head_max_full_logit_rows(),
            Self::GlmLoop(r) => r.lm_head_max_full_logit_rows(),
        }
    }

    pub fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self {
            Self::DeepseekV41(r) => r.gather_full_logits_range(comm, row_start, num_rows, stream),
            Self::Mistral5(r) => r.gather_full_logits_range(comm, row_start, num_rows, stream),
            Self::GlmLoop(r) => r.gather_full_logits_range(comm, row_start, num_rows, stream),
        }
    }

    #[inline]
    pub fn usable_kv_blocks(&self) -> usize {
        match self {
            Self::DeepseekV41(r) => r.usable_kv_blocks(),
            Self::Mistral5(r) => r.usable_kv_blocks(),
            Self::GlmLoop(r) => r.usable_kv_blocks(),
        }
    }

    /// Context blocks whose rows are on the cards: the first ones. The rest lies in CPU RAM.
    pub fn kv_blocks_on_card(&self) -> usize {
        match self {
            Self::DeepseekV41(_) | Self::Mistral5(_) => self.usable_kv_blocks(),
            Self::GlmLoop(r) => r.kv_blocks_on_card(),
        }
    }

    #[inline]
    pub fn usable_gdn_slots(&self) -> usize {
        match self {
            Self::DeepseekV41(r) => r.usable_gdn_slots(),
            Self::Mistral5(r) => r.usable_gdn_slots(),
            Self::GlmLoop(r) => r.usable_gdn_slots(),
        }
    }

    #[inline]
    pub fn num_gdn_prefix_slots(&self) -> usize {
        match self {
            Self::DeepseekV41(r) => r.num_gdn_prefix_slots(),
            Self::Mistral5(r) => r.num_gdn_prefix_slots(),
            Self::GlmLoop(r) => r.num_gdn_prefix_slots(),
        }
    }

    #[inline]
    pub fn graph_max_kv_len(&self) -> i32 {
        match self {
            Self::DeepseekV41(r) => r.graph_max_kv_len(),
            Self::Mistral5(r) => r.graph_max_kv_len(),
            Self::GlmLoop(r) => r.graph_max_kv_len(),
        }
    }

    pub fn restore_gdn_states(
        &mut self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.restore_gdn_states(copies, stream),
            Self::Mistral5(r) => r.restore_gdn_states(copies, stream),
            Self::GlmLoop(r) => r.restore_gdn_states(copies, stream),
        }
    }

    pub fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.save_gdn_states(copies, stream),
            Self::Mistral5(r) => r.save_gdn_states(copies, stream),
            Self::GlmLoop(r) => r.save_gdn_states(copies, stream),
        }
    }

    pub fn copy_kv_blocks(
        &mut self,
        tp_comm: Option<&Comm>,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::DeepseekV41(r) => r.copy_kv_blocks(tp_comm, src_blocks, dst_blocks, stream),
            Self::Mistral5(r) => r.copy_kv_blocks_host(src_blocks, dst_blocks, stream),
            Self::GlmLoop(r) => r.copy_kv_blocks(src_blocks, dst_blocks, stream),
        }
    }
}
