// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 (`glm_loop`): 78 layers, of which 28 run twice.
//
//   - Attention reads the 2,048 positions an index search picked; most layers reuse the picks of an
//     earlier one. All heads of a layer share one row of 576 values per position, kept in 4 bits, and
//     queries go into that latent space instead of the keys coming out of it.
//   - The second cycle of the loop reads the picks and rows of the first and, in the same softmax,
//     its own rows of the last 128 positions. A gate mixes the input of each cycle back in.
//   - 256 experts per layer in FITQ format, 8 per token, beside a shared one.
//   - Every card holds the whole context of its stage; heads, experts and dense width are split. Rows of
//     the context for which it has no room lie in CPU RAM.

mod attention;
#[cfg(test)]
mod bench;
mod buffers;
mod cache;
mod dense;
mod draft;
#[cfg(test)]
mod draft_tests;
mod ffn;
mod forward;
mod halves;
mod init;
mod link;
#[cfg(test)]
mod operator_times;
#[cfg(test)]
mod original_tests;
#[cfg(test)]
mod picture_tests;
mod pictures;
#[cfg(test)]
mod reference_tests;
#[cfg(test)]
mod repeat_tests;
mod schedule;
mod search;
mod shape;
#[cfg(test)]
mod shared_blocks_tests;
mod side;
mod tiers;
#[cfg(test)]
mod upload_tests;
mod weights;

use std::sync::Arc;

use anyhow::Result;
use r80_ops::{Comm, DeviceBuffer, DevicePtr, OnecatStream, Session, WholeNumbers};
use r80_plan::AccelerationProfile;
use r80_weights::WeightArena;

use crate::blocks::host_slab::HostTierView;
use crate::blocks::{HostWordTable, RingDrafter, StepDeviceStaging, UnifiedLmHead};
use crate::{GraphCaptureDims, StepInput};

use buffers::Buffers;
use cache::ContextCache;
use link::StageLink;
use pictures::{Pictures, Turns};
use schedule::Schedule;
use side::SideStream;
use tiers::blocks_in_use;
use weights::{GlmLayer, LoopGate};

/// The sizes that every part of the model needs.
#[derive(Debug, Clone, Copy)]
struct Dims {
    hidden: usize,
    q_lora: usize,
    latent: usize,
    key: usize,
    rope: usize,
    value: usize,
    rope_theta: f32,
    rms_eps: f32,
    index_heads: usize,
    index_dim: usize,
    index_topk: usize,
    index_eps: f32,
    experts: usize,
    top_k: usize,
    routed_scale: f32,
    block_size: i32,
    max_batch: usize,
    max_context: usize,
    graph_max_kv_len: i32,
}

/// One rank of one pipeline stage.
pub struct GlmLoopRank {
    _arena: WeightArena,
    rank: usize,
    tp_size: usize,
    first_layer: usize,
    dims: Dims,
    schedule: Schedule,
    layers: Vec<GlmLayer>,
    gates: Vec<LoopGate>,
    /// The word table in CPU RAM and its number of rows.
    embed: Option<(Arc<HostWordTable>, i32)>,
    /// On the first stage, if the pack has a picture part.
    pictures: Option<Pictures>,
    turns: Turns,
    final_norm: Option<DevicePtr>,
    lm_head: UnifiedLmHead,
    step_io: StepDeviceStaging,
    cache: ContextCache,
    buf: Buffers,
    pub(crate) link: StageLink,
    /// On the last stage, if the model has one.
    drafter: Option<RingDrafter>,
    accel: AccelerationProfile,
    /// Partial sums cross from card to card in 8 bits.
    sums_in_8_bits: bool,
    /// Room for the dense matrices of a block, if long steps multiply in INT8.
    whole_numbers: Option<WholeNumbers>,
    /// The most rows of one such sum: all of a step, except in measurements.
    rows_per_sum: usize,
    side: SideStream,
    /// Steps of more rows run in halves, if the sums take long.
    whole_rows: usize,
    /// Steps in halves of up to this many rows give them to the experts all at once.
    expert_rows: usize,
    /// Whether the cards share the index searches, if not decided by their length.
    share_searches: Option<bool>,
    /// The step at hand checks drafts: its words are needed for every row.
    verifying: bool,
}

impl GlmLoopRank {
    pub fn stage_layer_range(&self) -> (usize, usize) {
        (self.first_layer, self.first_layer + self.layers.len())
    }

    pub fn is_first_stage(&self) -> bool {
        self.embed.is_some()
    }

    pub fn is_last_stage(&self) -> bool {
        self.lm_head.is_active()
    }

    pub fn max_batch_cap(&self) -> usize {
        self.dims.max_batch
    }

    pub fn lm_head_max_full_logit_rows(&self) -> usize {
        self.lm_head.max_full_logit_rows()
    }

    pub fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const std::ffi::c_void> {
        self.lm_head
            .gather_full_logits_range(comm, row_start, num_rows, stream)
    }

    pub fn copy_kv_blocks(
        &self,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.cache.copy_blocks(src_blocks, dst_blocks, stream)
    }

    /// Blocks whose rows are on the card.
    pub(crate) fn kv_blocks_on_card(&self) -> usize {
        self.cache.blocks_on_card()
    }

    /// What this stage needs in CPU RAM to resume a prompt later.
    pub(crate) fn host_tier_view(&self) -> HostTierView {
        let drafter = self.drafter.as_ref();
        let slots = drafter.map_or_else(Vec::new, RingDrafter::slot_rows);
        self.cache.host_tier_view(slots)
    }

    pub(crate) fn note_host_moves(
        &mut self,
        out: &[(usize, usize)],
        back: &[(usize, usize)],
        blocks_back: bool,
    ) -> Result<()> {
        self.cache.note_host_moves(out, back, blocks_back)
    }

    /// Moves what belongs to a state slot between active slots and kept ones.
    fn copy_slots(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.cache.copy_slots(copies, stream)?;
        let drafter = self.drafter.as_ref();
        drafter.map_or(Ok(()), |d| d.copy_slots(copies, stream))
    }

    /// Keeps the state of an active slot as it was behind token `end`, though later steps went on from there.
    pub(crate) fn keep_slot(
        &mut self,
        slots: (i32, i32),
        end: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.cache.keep_slot(slots, end, stream)?;
        let drafter = self.drafter.as_ref();
        drafter.map_or(Ok(()), |d| d.copy_slots(&[slots], stream))
    }

    fn note_ends(&mut self, input: &StepInput) {
        self.cache.note_ends(
            &input.state_slots,
            &input.query_start_loc,
            &input.positions[..input.positions.len().min(input.num_tokens.max(0) as usize)],
        );
    }

    /// Gets the rows in CPU RAM ready for a step of `tokens` tokens, outside of its captured part. A step that runs
    /// without a graph says which blocks it reads.
    fn prepare_tiers(
        &mut self,
        chunk: Option<&StepInput>,
        tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(tiers) = &mut self.cache.tiers else {
            return Ok(());
        };
        let blocks = chunk.map(|input| {
            let ends = input.query_start_loc.iter().skip(1).map(|&end| {
                let last = usize::try_from(end - 1).ok();
                let position = last.and_then(|at| input.positions.get(at));
                position.map_or(0, |&p| usize::try_from(p).unwrap_or(0))
            });
            let row = input.max_blocks_per_seq as usize;
            blocks_in_use(&input.block_table, row, ends, self.dims.block_size as usize)
        });
        tiers.prepare(tokens, blocks, stream)
    }

    /// Gets a captured step ready that checks `verify_k - 1` drafts per sequence.
    pub fn prepare_verify_capture(
        &mut self,
        batch_size: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.prepare_tiers(None, batch_size * verify_k, stream)?;
        let dims = self.step_io.prepare_verify_graph_capture(
            batch_size,
            verify_k,
            self.cache.dummy_block(),
            self.dims.block_size,
            self.cache.dummy_slot(),
            self.dims.graph_max_kv_len,
            stream,
        )?;
        self.verifying = true;
        Ok(dims)
    }

    pub fn set_verifying(&mut self, on: bool) {
        self.verifying = on;
    }

    pub fn prepare_verify_replay(
        &mut self,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.note_ends(input);
        self.turns.note(input, stream)?;
        self.prepare_tiers(None, batch_bucket * verify_k, stream)?;
        self.step_io.prepare_verify_step_replay(
            input,
            batch_bucket,
            verify_k,
            self.cache.dummy_block(),
            self.cache.dummy_slot(),
            stream,
        )
    }

    /// The words of a captured verify step, if the cards already agreed on them in the graph.
    pub fn verify_tokens_buf(&self) -> Option<&DeviceBuffer> {
        (self.is_last_stage()
            && self.lm_head.is_sharded()
            && self.lm_head.p2p_ll_handle().is_some())
        .then_some(&self.lm_head.d_verify_tokens)
    }

    /// Full FP16 logits of the last verify step, for requests that sample.
    pub fn materialize_verify_logits_fp16(
        &self,
        sess: &Session,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.is_last_stage() || !self.lm_head.finds_words_without_scores() || num_rows <= 0 {
            return Ok(());
        }
        let scratch = self.buf.scratch();
        self.lm_head.project_logits_only(
            sess,
            DevicePtr::from_buf(&self.buf.attn_in),
            num_rows,
            r80_ops::DeviceMutPtr::from_buf(scratch),
            scratch.len(),
            0,
            4096,
            stream,
        )
    }
}

#[cfg(test)]
impl Dims {
    fn glm54_for_tests() -> Self {
        Self {
            hidden: 6144,
            q_lora: 2048,
            latent: 512,
            key: 192,
            rope: 64,
            value: 256,
            rope_theta: 8.0e6,
            rms_eps: 1e-5,
            index_heads: 32,
            index_dim: 128,
            index_topk: 2048,
            index_eps: 1e-6,
            experts: 256,
            top_k: 8,
            routed_scale: 2.5,
            block_size: 16,
            max_batch: 8,
            max_context: 524_288,
            graph_max_kv_len: 524_288,
        }
    }
}
