// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Mistral 5 auxiliary VRAM budget helpers (down_rep, static M8, LM-head copies).

use crate::config::EngineConfig;
use crate::mistral5_config::{gdp_conv_channels, local_vocab_size, mistral5_moe_layer_count};
use crate::model_config::ModelConfig;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

fn pick_m8_geom_ok(n: usize, k: usize) -> Option<(usize, usize)> {
    const RULES: [(usize, usize, usize, usize, usize); 6] = [
        (16_384, usize::MAX, 32, 128, 8),
        (1025, usize::MAX, 16, 256, 8),
        (1, 1024, 8, 512, 8),
        (1, usize::MAX, 16, 256, 8),
        (1, usize::MAX, 32, 128, 8),
        (1, usize::MAX, 32, 64, 4),
    ];
    if n == 0 || k == 0 {
        return None;
    }
    RULES
        .into_iter()
        .find(|&(lo, hi, nt, kt, _)| {
            n >= lo && n <= hi && n.is_multiple_of(nt) && k.is_multiple_of(kt)
        })
        .map(|(_, _, nt, _, w)| (nt, w))
}

/// Exact per-rank VRAM reserved for replicated `down_proj_rep` + fused `down_gate_shared_m8`
/// (`down + gate + shared_w1`), matching `buffers.rs` and `runner.rs`.
pub(crate) fn estimate_mistral5_down_rep_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    mtp_kv_l: usize,
) -> u64 {
    let tp = config.tp_size.max(1);
    let n_moe = mistral5_moe_layer_count(c);
    if tp <= 1 || n_moe == 0 || c.moe_latent_dim == 0 {
        return 0;
    }
    let total = n_moe.div_ceil(config.pp_size.max(1)) + usize::from(mtp_kv_l > 0);
    let shared_loc = (c.shared_expert_intermediate_size / tp).max(1);
    let rows = 2 * c.moe_latent_dim + c.num_experts.max(1) + shared_loc;
    ((total * rows * c.hidden_size * 2) as u64).next_multiple_of(MIB)
}

/// VRAM-gated `down_rep_cache` reservation (requires `>= 2 GiB` post-cache headroom so
/// ultra-tight checkpoints fall back to the zero-copy sharded `down_proj + AllGather` path).
pub(crate) fn estimate_mistral5_down_rep_bytes_gated(
    config: &EngineConfig,
    c: &ModelConfig,
    mtp_kv_l: usize,
    free_after_base: u64,
) -> u64 {
    let raw = estimate_mistral5_down_rep_bytes(config, c, mtp_kv_l);
    if raw > 0 && free_after_base >= raw.saturating_add(2 * GIB) {
        raw
    } else {
        0
    }
}

/// Exact per-rank VRAM used by `pack_mistral5_static_m8` when `free_after_weights` clears
/// `MIN_FREE_AFTER_STATIC_M8` (`5 GiB`), matching `m8_pack.rs`.
pub(crate) fn estimate_mistral5_static_m8_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    mtp_kv_l: usize,
    free_after_weights: u64,
) -> u64 {
    const MIN_FREE_AFTER_STATIC_M8: u64 = 5 * GIB;
    let (tp, pp, h) = (
        config.tp_size.max(1),
        config.pp_size.max(1),
        c.hidden_size.max(1),
    );
    let lin = |n, k| pick_m8_geom_ok(n, k).map_or(0, |_| (n as u64) * (k as u64) * 2);
    let mut est = 0u64;
    if c.num_gdn_layers() > 0 {
        let (lv, vd, r) = (
            (c.linear_num_value_heads / tp).max(1),
            c.linear_value_head_dim.max(1),
            c.gdp_householder_rank.max(1),
        );
        let gdp_n = (gdp_conv_channels(c, tp) + lv * vd + lv + r * lv).next_multiple_of(32);
        est += (c.num_gdn_layers().div_ceil(pp) as u64) * (lin(gdp_n, h) + lin(h, lv * vd));
    }
    let n_dsa = c.num_full_attention_layers().div_ceil(pp) + mtp_kv_l;
    if n_dsa > 0 {
        let dsa_q = (c.num_attention_heads / tp).max(1) * c.head_dim.max(1);
        let dsa_kv = 2 * ((c.num_key_value_heads / tp).max(1) * c.head_dim.max(1));
        let (idx_d, idx_h) = (c.dsa_head_dim.max(64), c.dsa_num_heads.max(1));
        let dsa_n = (dsa_q + dsa_kv + idx_d + idx_h).next_multiple_of(16);
        est += (n_dsa as u64) * (lin(dsa_n, h) + lin(idx_h * idx_d, h) + lin(h, dsa_q));
    }
    if c.num_dense_ffn_layers() > 0 {
        let il = (c.intermediate_size / tp).max(1);
        est += (c.num_dense_ffn_layers().div_ceil(pp) as u64) * (lin(il, h) + lin(h, il));
    }
    let n_moe = mistral5_moe_layer_count(c).div_ceil(pp);
    if n_moe > 0 {
        let (lat, ne) = (c.moe_latent_dim.max(1), c.num_experts.max(1));
        let ll = (c.moe_latent_dim / tp).max(1);
        let sl = (c.shared_expert_intermediate_size / tp).max(1);
        let fused_dgs = tp > 1
            && pick_m8_geom_ok(lat + ne + sl, h)
                .is_some_and(|(t, w)| (w == 8 || w == 16) && (lat + ne).is_multiple_of(t));
        let fused_dg = fused_dgs
            || (tp > 1 && pick_m8_geom_ok(lat + ne, h).is_some_and(|(_, w)| w == 8 || w == 16));
        let k_pad = (sl + ll).next_multiple_of(256);
        let up_b = if (sl & 15) == 0 && (ll & 15) == 0 && pick_m8_geom_ok(h, k_pad).is_some() {
            (h as u64) * (k_pad as u64) * 2
        } else {
            lin(h, ll) + lin(h, sl)
        };
        let per = u64::from(!fused_dg) * lin(ne, h) + u64::from(!fused_dgs) * lin(sl, h) + up_b;
        est += ((n_moe + usize::from(mtp_kv_l > 0)) as u64) * per;
    }
    if mtp_kv_l > 0 {
        est += lin(h, 2 * h);
    }
    est += lin(local_vocab_size(c, tp), h);
    if est > 0 && free_after_weights >= est.saturating_add(MIN_FREE_AFTER_STATIC_M8) {
        est
    } else {
        0
    }
}

/// Exact per-rank VRAM used by `UnifiedLmHead::init_qpn8_qpn4_heads` (INT8-QPN8 + INT4-QPN4
/// codes and FP16 scales), matching `buffers.rs` and `lm_head_quant.rs`.
pub(crate) fn estimate_mistral5_lm_qpn_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    free_after_m8: u64,
) -> u64 {
    let (tp, h) = (config.tp_size.max(1), c.hidden_size);
    let lv = local_vocab_size(c, tp);
    if lv == 0 || !lv.is_multiple_of(32) || h == 0 || !h.is_multiple_of(128) {
        return 0;
    }
    let (lv64, h64) = (lv as u64, h as u64);
    let q8 = lv64 * h64 + (h64 / 128) * lv64 * 2;
    let q4 = (lv64 * h64) / 2 + (h64 / 64) * lv64 * 2;
    if free_after_m8 >= q8 + q4 + 2 * GIB {
        q8 + q4
    } else if free_after_m8 >= q8 + 2 * GIB {
        q8
    } else {
        0
    }
}

/// Exact per-rank VRAM used by `UnifiedLmHead::init_sm8_scan`: 4 bits per weight plus one FP16
/// scale per 128 inputs, for the 64-row-padded local vocabulary of an SM8 pack.
pub(crate) fn estimate_mistral5_lm_scan_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    free_after_base: u64,
) -> u64 {
    let n = local_vocab_size(c, config.tp_size.max(1)).next_multiple_of(64) as u64;
    let k = c.hidden_size as u64;
    if !(2048..=1 << 18).contains(&n) || !(128..=8192).contains(&k) || !k.is_multiple_of(128) {
        return 0;
    }
    let bytes = n * k / 2 + n * k / 64;
    if free_after_base >= bytes + 2 * GIB {
        bytes
    } else {
        0
    }
}
