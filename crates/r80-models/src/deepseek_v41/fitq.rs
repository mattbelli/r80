// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — DeepSeek-V4.1 expert formats: MXFP4 and FITQ 1.0, layer by layer.

use r80_ops::{DeviceBuffer, DevicePtr, OnecatQuantLayout};
use r80_weights::WeightArena;

pub(super) use crate::blocks::fitq_experts::{
    FitqExpertWeights, bind_fitq_layer, run_fitq_experts,
};

pub(super) struct Mxfp4ExpertWeights {
    pub(super) w13_codes: DevicePtr,
    pub(super) w13_scales: DevicePtr,
    pub(super) w13_gscales: DeviceBuffer,
    pub(super) w2_codes: DevicePtr,
    pub(super) w2_scales: DevicePtr,
    pub(super) w2_gscales: DeviceBuffer,
    pub(super) inter_local: i32,
    pub(super) qpn_prepacked: bool,
    pub(super) moe_layout: OnecatQuantLayout,
}

pub(super) enum ExpertWeights {
    Mxfp4(Mxfp4ExpertWeights),
    Fitq(Box<FitqExpertWeights>),
}

/// Scans `[start_layer..end_layer)` across both MXFP4 and FITQ hybrid layers to determine the
/// maximum local MoE intermediate width needed for workspace sizing (e.g. 640 on TP=4 rotated
/// FITQ stages, 768 on TP=3, 576 on TP=4 pure MXFP4).
pub(super) fn resolve_moe_inter_local_cap(
    arena: &WeightArena,
    start_layer: usize,
    end_layer: usize,
    fallback_inter_local: i32,
) -> i32 {
    let mut cap = 0i32;
    for l in start_layer..end_layer {
        let lp = format!("layers.{l}");
        if let Some((m, _)) = arena.get_opt(&format!("{lp}.ffn.experts.w13.weight"))
            && m.shape.len() >= 2
        {
            cap = cap.max((m.shape[1] / 2) as i32);
        } else if let Some((m, _)) = arena.get_opt(&format!("{lp}.ffn.experts.fitq_w1.svh"))
            && m.shape.len() >= 2
        {
            cap = cap.max(m.shape[1] as i32);
        }
    }
    if cap > 0 {
        cap
    } else {
        fallback_inter_local.max(1)
    }
}
