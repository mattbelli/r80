// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Drafts for GLM-5.4: a DFlash2 model that reads the residual stream after five of the
// 106 passes. Its context rows are written at the end of each forward pass, so a window kept right
// after a step holds them too.

use std::sync::Barrier;

use anyhow::{Context, Result, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, Session};
use r80_plan::ModelConfig;

use crate::blocks::dflash2::{
    Anchor, DraftTarget, DrafterSource, RingDrafter, RingDrafterConfig, VerifiedStep,
};
use crate::blocks::lm_head_sample::DrawRows;
use crate::blocks::{DraftTicket, Drafts, Draw};

use super::init::{WIDEST_ROWS, number};
use super::schedule::Schedule;
use super::{Dims, GlmLoopRank};

/// The place of a rank in its stage.
#[derive(Debug, Clone, Copy)]
pub(super) struct Share {
    pub(super) rank: usize,
    pub(super) tp_size: usize,
}

/// Words at a temperature are drafted from sharper scores than the drafter's own: it is less sure than the model, and
/// it knows nothing of a limit like top-p 0.95. The words that come out are the model's own draws at any sharpness.
const SHARPNESS: f32 = 1.5;

/// Loads the drafter of a stage that runs all passes the drafter reads.
pub(super) fn load(
    sess: &Session,
    from: &DrafterSource<'_>,
    share: Share,
    cfg: &ModelConfig,
    dims: &Dims,
    max_step_tokens: usize,
    schedule: &Schedule,
) -> Result<RingDrafter> {
    let drafter = RingDrafter::load(
        sess,
        from,
        &RingDrafterConfig {
            rank: share.rank,
            tp_size: share.tp_size,
            vocab_size: cfg.vocab_size,
            words: match cfg.unpadded_vocab_size {
                0 => cfg.vocab_size,
                words => words,
            },
            hidden_size: dims.hidden,
            rms_eps: dims.rms_eps,
            rope_theta: cfg.rope_theta,
            max_context: dims.max_context,
            max_batch: dims.max_batch,
            max_step_tokens,
            verify_rows: WIDEST_ROWS,
            verify_tokens: dims.verify_tokens(),
            dummy_slot: dims.max_batch as i32,
            sharpness: number("ONECAT_GLM_DRAFT_SHARPNESS")?.unwrap_or(SHARPNESS),
        },
        sess.compute_stream(),
    )?;
    ensure!(
        drafter.rows() == GlmLoopRank::VERIFY_ROWS,
        "a verify step checks {} words, the drafter works on {}",
        GlmLoopRank::VERIFY_ROWS,
        drafter.rows()
    );
    let first = schedule.passes_before;
    let here = first..first + schedule.passes.len();
    let ids = drafter.target_layer_ids();
    ensure!(
        ids.iter().all(|id| here.contains(id)),
        "the drafter reads the model after the passes {ids:?}, this stage runs {here:?}"
    );
    Ok(drafter)
}

/// The pieces of the model that a draft pass needs, apart from the drafter itself.
macro_rules! draft_target {
    ($model:expr, $sess:expr, $comm:expr) => {
        DraftTarget {
            sess: $sess,
            comm: $comm,
            lm_head: &$model.lm_head,
            workspace: $model.buf.scratch(),
        }
    };
}

impl GlmLoopRank {
    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    pub fn can_draw_words(&self) -> bool {
        let drafter = self.drafter.as_ref();
        self.lm_head.vocab_owned() && drafter.is_some_and(|d| d.draws().supported())
    }

    /// How each sequence of the next step draws its words on the cards.
    pub fn set_gpu_draws(&mut self, draws: &[Draw], stream: OnecatStream) -> Result<()> {
        let drafter = self.drafter.as_mut();
        drafter.map_or(Ok(()), |d| d.set_draws(draws, stream))
    }

    /// Draws the word of every verify row.
    pub fn draw_verify_tokens(
        &self,
        comm: Option<&Comm>,
        verify_k: usize,
        num_rows: usize,
        out_token_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let drafter = self.drafter.as_ref();
        let rows = DrawRows {
            draws: drafter.context("draws without a drafter")?.draws(),
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            rows_per_seq: verify_k,
            num_rows,
        };
        self.lm_head.draw_words(comm, &rows, out_token_ids, stream)
    }

    pub fn capture_draft_graphs(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        buckets: &[usize],
        barrier: Option<&Barrier>,
        stream: OnecatStream,
    ) -> Result<Vec<usize>> {
        let on = draft_target!(self, sess, comm);
        match self.drafter.as_mut() {
            Some(drafter) => drafter.capture(&on, self.rank, buckets, barrier, stream),
            None => Ok(Vec::new()),
        }
    }

    pub fn wait_verified_read(&self, stream: OnecatStream) -> Result<()> {
        let drafter = self.drafter.as_ref();
        drafter.map_or(Ok(()), |d| d.wait_verified_read(stream))
    }

    pub fn record_verify_done(&self, stream: OnecatStream) -> Result<()> {
        let drafter = self.drafter.as_ref();
        drafter.map_or(Ok(()), |d| d.record_verify_done(stream))
    }

    /// Drafts behind the verify step that was just launched, whose words nobody has read yet.
    /// They are in `words`, or where a captured step leaves them.
    pub fn draft_after_verify(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        words: Option<&DeviceBuffer>,
        sequences: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<Option<DraftTicket>> {
        let on = draft_target!(self, sess, comm);
        let step = VerifiedStep {
            input: &self.step_io,
            words: words.unwrap_or(&self.lm_head.d_verify_tokens),
            sequences,
            rows: verify_k,
        };
        match self.drafter.as_mut() {
            Some(drafter) => drafter.draft_after_verify(&on, &step, stream),
            None => Ok(None),
        }
    }

    /// Drafts behind the given words. `uploaded` fires once the card has read the CPU's side.
    pub fn draft_from(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        anchors: &[Anchor],
        uploaded: Option<&Event>,
        stream: OnecatStream,
    ) -> Result<Option<DraftTicket>> {
        let on = draft_target!(self, sess, comm);
        match self.drafter.as_mut() {
            Some(drafter) => drafter.draft_from(&on, anchors, uploaded, stream),
            None => Ok(None),
        }
    }

    /// The same, and waits. Only rank 0 gets the drafts.
    pub fn draft_now(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        anchors: &[Anchor],
        stream: OnecatStream,
    ) -> Result<Drafts> {
        match self.draft_from(sess, comm, anchors, None, stream)? {
            Some(ticket) => ticket.finish(),
            None => {
                ops_mem::stream_sync(stream)?;
                Ok(Drafts::default())
            }
        }
    }
}
