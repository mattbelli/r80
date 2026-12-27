// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 side streams: work that runs next to a block's main path (decode).
// Pure safe Rust (zero unsafe, zero panic).
//
// The shortcut input of a block's MoE is ready before its mixer starts, so one decode block runs as
//   main: [mixer inputs + down_proj + gate] -> mixer -> all-reduce -> shared_w1 --+-> epilogue
//   lane:                                  \-> top-k -> experts -> latent all-reduce /
// All streams are captured into one CUDA graph. A lane has a lower priority than the main stream:
// expert blocks fill the SMs that the mixer's short kernels leave free. SM8 and FITQ weights exist only
// in the SM80 library, whose route-sum all-reduce has its own mailbox for this overlap.

use anyhow::Result;
use r80_ops::mem as ops_mem;
use r80_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, OnecatDtype, OnecatStream, Session, Sm8Act, Sm8Matrix,
    Sm8Multi, Stream,
};

use crate::LinearWeight;

use super::moe::can_fuse_route_sum_ar;
use super::types::{
    Mistral5BlockWeights, Mistral5ExecView, Mistral5FfnWeights, Mistral5LatentMoEWeights,
    Mistral5MixerWeights, Mistral5MtpWeights, Mistral5Scratch,
};

/// Side stream for work that runs next to the main path of a block.
pub(super) struct SideLane {
    stream: Stream,
    ev_fork: Event,
    ev_join: Event,
}

/// `moe`: routed experts next to the mixer. `dsa`: index search next to the attention inputs.
pub(super) struct SideLanes {
    pub(super) moe: SideLane,
    pub(super) dsa: SideLane,
}

impl SideLane {
    fn new(sess: &Session, high_priority: bool) -> Result<Self> {
        Ok(Self {
            stream: Stream::new(sess, high_priority)?,
            ev_fork: Event::new(sess, false)?,
            ev_join: Event::new(sess, false)?,
        })
    }

    /// Starts the lane after everything queued on `main` so far and returns its stream.
    pub(super) fn fork(&self, main: OnecatStream) -> Result<OnecatStream> {
        ops_mem::event_record(&self.ev_fork, main)?;
        ops_mem::stream_wait_event(self.stream.raw(), &self.ev_fork)?;
        Ok(self.stream.raw())
    }

    /// Marks the end of the work that `join` waits for.
    pub(super) fn finish(&self) -> Result<()> {
        ops_mem::event_record(&self.ev_join, self.stream.raw())
    }

    pub(super) fn join(&self, main: OnecatStream) -> Result<()> {
        ops_mem::stream_wait_event(main, &self.ev_join)
    }
}

impl SideLanes {
    pub(super) fn new(sess: &Session) -> Result<Self> {
        Ok(Self {
            moe: SideLane::new(sess, false)?,
            dsa: SideLane::new(sess, true)?,
        })
    }
}

/// Start of the expert lane's part of `d_workspace`. The mixer of a forked block stays below it.
pub(super) fn lane_workspace_offset(sc: &Mistral5Scratch) -> usize {
    sc.d_workspace.len() / 2 / 4096 * 4096
}

/// One block whose routed experts run on the lane during this step.
pub(super) struct MoeFork<'a> {
    lane: &'a SideLane,
    comm: &'a Comm,
    moe: &'a Mistral5LatentMoEWeights,
    down: &'a Sm8Matrix,
    gate: &'a Sm8Matrix,
}

impl MoeFork<'_> {
    /// Adds `down_proj` and `gate` (both read the shortcut input) to `launch`.
    pub(super) fn add_inputs(
        &self,
        launch: Sm8Multi,
        sc: &Mistral5Scratch,
        latent_dim: i32,
        num_experts: i32,
    ) -> Result<Sm8Multi> {
        let shortcut = DevicePtr::from_buf(&sc.d_norm2);
        launch
            .segment(
                DeviceMutPtr::from_buf(&sc.d_latent_full),
                0,
                latent_dim,
                Sm8Act::None,
                OnecatDtype::ONECAT_DTYPE_FP16,
            )?
            .part(shortcut, 0, self.down)?
            .segment(
                DeviceMutPtr::from_buf(&sc.d_router_logits),
                0,
                num_experts,
                Sm8Act::None,
                OnecatDtype::ONECAT_DTYPE_FP32,
            )?
            .part(shortcut, 0, self.gate)
    }
}

impl Mistral5ExecView<'_> {
    /// `Some` when `block` can run its routed experts next to its mixer. Needs the fused decode
    /// all-reduces (`fuse_ar`), a shortcut input, and SM8 + FITQ weights.
    pub(super) fn plan_moe_fork<'b>(
        &'b self,
        comm: Option<&'b Comm>,
        block: &'b Mistral5BlockWeights,
        num_tokens: i32,
        fuse_ar: bool,
    ) -> Option<MoeFork<'b>> {
        let Mistral5FfnWeights::LatentMoE(moe) = &block.ffn else {
            return None;
        };
        let sm8_mixer = match &block.mixer {
            Mistral5MixerWeights::Gdp(g) => g.sm8_in.is_some(),
            Mistral5MixerWeights::Dsa(d) => d.sm8_in.is_some(),
        };
        if !sm8_mixer || moe.shortcut_read_logit.is_null() {
            return None;
        }
        self.plan_experts(comm, moe, num_tokens, fuse_ar)
    }

    /// The same for a draft layer with a shortcut, whose input is `shortcut_norm(x)` in `d_norm2`.
    pub(super) fn plan_mtp_fork<'b>(
        &'b self,
        comm: Option<&'b Comm>,
        mtp: &'b Mistral5MtpWeights,
        num_tokens: i32,
        fuse_ar: bool,
    ) -> Option<MoeFork<'b>> {
        if mtp.dsa.sm8_in.is_none() || mtp.moe.shortcut_norm.is_null() {
            return None;
        }
        self.plan_experts(comm, &mtp.moe, num_tokens, fuse_ar)
    }

    fn plan_experts<'b>(
        &'b self,
        comm: Option<&'b Comm>,
        moe: &'b Mistral5LatentMoEWeights,
        num_tokens: i32,
        fuse_ar: bool,
    ) -> Option<MoeFork<'b>> {
        let (sh, lanes, comm) = (self.shared, self.lanes?, comm?);
        let (LinearWeight::Sm8(down), Some(gate)) = (&moe.down_proj, &moe.gate_sm8) else {
            return None;
        };
        let ready = moe.fitq.is_some()
            && matches!(moe.shared_w1, LinearWeight::Sm8(_))
            && down.n_pad == sh.moe_latent_dim
            && can_fuse_route_sum_ar(
                fuse_ar,
                num_tokens,
                sh.top_k,
                sh.moe_latent_dim,
                self.scratch.d_moe_normed.len(),
            );
        ready.then_some(MoeFork {
            lane: &lanes.moe,
            comm,
            moe,
            down,
            gate,
        })
    }

    /// Runs top-k, experts and the latent all-reduce on the lane once the work queued on `stream` is
    /// done. `own_inputs` also runs `down_proj` and `gate` there instead of in the mixer's launch.
    /// The lane uses the workspace from `lane_workspace_offset` on.
    pub(super) fn start_moe_fork(
        &self,
        sess: &Session,
        fork: &MoeFork<'_>,
        num_tokens: i32,
        own_inputs: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let sc = self.scratch;
        let ws_start = lane_workspace_offset(sc);
        let ws = DeviceMutPtr::from_buf_offset(&sc.d_workspace, ws_start);
        let lane = fork.lane.fork(stream)?;
        if own_inputs {
            let (latent, experts) = (self.shared.moe_latent_dim, self.shared.num_experts);
            fork.add_inputs(Sm8Multi::new(num_tokens, 0.0), sc, latent, experts)?
                .run(sess, lane)?;
        }
        self.route_topk_from_logits(fork.moe, num_tokens, lane)?;
        self.fitq_experts(
            sess,
            fork.moe,
            DevicePtr::from_buf(&sc.d_latent_full),
            (ws, sc.d_workspace.len() - ws_start),
            num_tokens,
            true,
            lane,
        )?;
        self.route_sum_all_reduce(fork.comm, fork.moe, num_tokens, lane)?;
        fork.lane.finish()
    }

    /// Shared expert on the post-mixer input, then the join and the fused epilogue into `out_buf`.
    pub(super) fn finish_moe_fork(
        &self,
        sess: &Session,
        fork: &MoeFork<'_>,
        ffn_in: DevicePtr,
        out_buf: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.shared_w1_forward(sess, fork.moe, ffn_in, num_tokens, stream)?;
        fork.lane.join(stream)?;
        self.moe_epilogue(
            sess,
            fork.moe,
            &self.scratch.d_moe_out,
            out_buf,
            num_tokens,
            stream,
        )
    }
}
