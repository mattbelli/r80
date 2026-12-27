// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 feed-forward blocks: dense SwiGLU, and routed FITQ experts beside a shared one.

use anyhow::Result;
use r80_ops::norm_hc as ops_norm;
use r80_ops::{
    DeviceMutPtr, DevicePtr, Event, Fp8TilesLaunch, OnecatDtype, OnecatMoeSigmoidTopkDesc,
};

use crate::blocks::fitq_experts::run_fitq_experts;

use super::forward::Step;
use super::weights::{FfnWeights, GlmLayer, MoeWeights};
use super::{GlmLoopRank, dense};

/// GLM's SiLU gates are not clamped.
const NO_LIMIT: f32 = 0.0;

impl GlmLoopRank {
    /// The feed-forward block of a layer: `output` is this rank's part of the sum, in FP16.
    pub(super) fn feed_forward(
        &self,
        layer: &GlmLayer,
        input: DevicePtr,
        output: DeviceMutPtr,
        step: &Step<'_>,
    ) -> Result<()> {
        match &layer.ffn {
            FfnWeights::Dense(w) => {
                let mid = self.buf.at(self.buf.ffn.mid);
                let launch = || Fp8TilesLaunch::new(step.dims.num_tokens);
                let first = launch().swiglu(&w.gate_up, input, mid)?;
                self.multiply(&first, dense::EVEN, step)?;
                let second = launch().plain(&w.down, mid.into(), output)?;
                self.multiply(&second, dense::PRODUCTS, step)
            }
            FfnWeights::Moe(moe) if self.side.helps(step) => {
                self.experts_side_by_side(moe, input, output, step)
            }
            FfnWeights::Moe(moe) => {
                self.score_experts(moe, input, step)?;
                self.pick_experts(moe, step)?;
                self.routed_experts(moe, input, output, None, step)?;
                self.add_shared_expert(moe, output, step)
            }
        }
    }

    /// The same for a short step: the shared expert runs beside the choice of the others and their products, and
    /// the program that adds these up adds it, too. Up to 16 tokens get the same bits as without this.
    fn experts_side_by_side(
        &self,
        moe: &MoeWeights,
        input: DevicePtr,
        output: DeviceMutPtr,
        step: &Step<'_>,
    ) -> Result<()> {
        const PLACE: usize = 0;
        let (b, parts) = (&self.buf, &self.buf.ffn);
        let (scores, fp32) = (b.at(parts.logits), OnecatDtype::ONECAT_DTYPE_FP32);
        let launch = || Fp8TilesLaunch::new(step.dims.num_tokens);
        self.side.run(PLACE, step, |step| {
            let (mid, sum) = (b.at(parts.mid), b.at(parts.shared));
            launch()
                .swiglu(&moe.shared.gate_up, input, mid)?
                .run(step.stream)?;
            launch()
                .plain_fp32(&moe.shared.down, mid.into(), sum)?
                .run(step.stream)
        })?;
        launch()
            .pair_sum(&moe.router, input, scores, fp32)?
            .run(step.stream)?;
        self.pick_experts(moe, step)?;
        let shared = (b.read(parts.shared), self.side.ended(PLACE));
        self.routed_experts(moe, input, output, Some(shared), step)
    }

    /// The router's scores and, as they read the same input, the first half of the shared expert.
    pub(super) fn score_experts(
        &self,
        moe: &MoeWeights,
        input: DevicePtr,
        step: &Step<'_>,
    ) -> Result<()> {
        let (b, parts) = (&self.buf, &self.buf.ffn);
        let (scores, fp32) = (b.at(parts.logits), OnecatDtype::ONECAT_DTYPE_FP32);
        let launch = Fp8TilesLaunch::new(step.dims.num_tokens)
            .swiglu(&moe.shared.gate_up, input, b.at(parts.mid))?
            .pair_sum(&moe.router, input, scores, fp32)?;
        self.multiply(&launch, dense::EVEN, step)
    }

    /// The second half of the shared expert, added to what the routed ones left in `output`.
    pub(super) fn add_shared_expert(
        &self,
        moe: &MoeWeights,
        output: DeviceMutPtr,
        step: &Step<'_>,
    ) -> Result<()> {
        let mid = self.buf.read(self.buf.ffn.mid);
        let launch =
            Fp8TilesLaunch::new(step.dims.num_tokens).onto(&moe.shared.down, mid, output)?;
        self.multiply(&launch, dense::PRODUCTS, step)
    }

    /// Picks the experts of every token by sigmoid score plus bias. Their weights are the plain
    /// scores, scaled so that they add up to the routed scale.
    pub(super) fn pick_experts(&self, moe: &MoeWeights, step: &Step<'_>) -> Result<()> {
        let (d, b, parts) = (&self.dims, &self.buf, &self.buf.ffn);
        let desc = OnecatMoeSigmoidTopkDesc {
            logits_fp32: b.read(parts.logits).as_typed_ptr::<f32>(),
            router_biases: moe.router_bias.as_typed_ptr::<f32>(),
            out_topk_ids: b.at(parts.ids).as_typed_mut_ptr::<i32>(),
            out_topk_weights: b.at(parts.weights).as_typed_mut_ptr::<f32>(),
            num_tokens: step.dims.num_tokens,
            num_experts: d.experts as i32,
            top_k: d.top_k as i32,
            routed_scale: d.routed_scale,
            bias_on_logits: false,
            ..Default::default()
        };
        ops_norm::moe_sigmoid_bias_topk_fp32(&desc, step.stream)
    }

    pub(super) fn routed_experts(
        &self,
        moe: &MoeWeights,
        input: DevicePtr,
        output: DeviceMutPtr,
        addend: Option<(DevicePtr, &Event)>,
        step: &Step<'_>,
    ) -> Result<()> {
        let (d, b, parts) = (&self.dims, &self.buf, &self.buf.ffn);
        let ids = b.read(parts.ids);
        #[cfg(test)]
        let ids = super::bench::picks_or(ids);
        run_fitq_experts(
            step.sess,
            &moe.experts,
            input,
            ids,
            b.read(parts.weights),
            output,
            OnecatDtype::ONECAT_DTYPE_FP16,
            b.at(parts.work),
            parts.work.len,
            step.dims.num_tokens,
            d.experts as i32,
            d.top_k as i32,
            d.hidden as i32,
            NO_LIMIT,
            addend,
            step.stream,
        )
    }
}
