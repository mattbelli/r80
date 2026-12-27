// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Words drawn on the GPUs: drafter and verify rows share the noise of a text position.

use anyhow::Result;
use r80_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream};

use super::DeepseekV41Rank;
use crate::blocks::Draw;
use crate::blocks::lm_head_sample::DrawRows;

/// The drafter is less sure than the model, so its scores are sharpened before the draw. The
/// output does not depend on it. Rounds per token against argmax drafts, 60 paired requests at
/// T = 1: -2.3% at 1, -4.6% (+- 1.0) at 1.5, -3.7% at 2.
pub(super) const DRAFT_SHARPNESS: f32 = 1.5;

impl DeepseekV41Rank {
    pub fn can_draw_words(&self) -> bool {
        let dspark = self.dspark.as_ref();
        self.lm_head.vocab_owned() && dspark.is_some_and(|d| d.gpu_draws.supported())
    }

    pub fn set_gpu_draws(&mut self, draws: &[Draw], stream: OnecatStream) -> Result<()> {
        match self.dspark.as_mut() {
            Some(dspark) => dspark.gpu_draws.set(draws, stream),
            None => Ok(()),
        }
    }

    pub fn draw_verify_tokens(
        &self,
        comm: Option<&Comm>,
        verify_k: usize,
        num_rows: usize,
        out_token_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let rows = DrawRows {
            draws: &self.dspark_ref()?.gpu_draws,
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            rows_per_seq: verify_k,
            num_rows,
        };
        self.lm_head.draw_words(comm, &rows, out_token_ids, stream)
    }
}
