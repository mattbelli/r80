// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Single Source of Truth for Muse-Glimmer 1.5 Hybrid SWA-2048 + Global KV Layout.
//
// Shared by `r80-plan` (VRAM budgeting) and `r80-models::muse_glimmer` (arena allocation),
// guaranteeing planner and allocator derive identical global/SWA layer counts, ring/tail block
// geometries, fixed SWA bytes (39 main SWA + optional 5 DFlash-2 SWA), and per-block global KV bytes.

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::KvCodecKind;
use crate::accel::OnecwPackProbe;
use crate::config::EngineConfig;
use crate::model_config::ModelConfig;

/// Default resident RadixCache SWA prefix-checkpoint slots when prefix caching is enabled.
/// Matches heavy multi-turn / shared-prefix fork workloads while keeping FP16 SWA snapshot
/// VRAM compact (~1.39 GiB for 24 slots across 39 main + 5 DFlash-2 SWA-2048 layers at TP=2).
pub const MUSE_GLIMMER_DEFAULT_PREFIX_SLOTS: usize = 24;

/// Canonical resolved KV cache geometry for Muse-Glimmer 1.5 iRoPE 3:1 (39 SWA-2048 + 13 Global)
/// plus optional DFlash-2 SWA-2048 assistant (5 layers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseGlimmerSwaLayout {
    pub global_main_layers: usize,
    pub swa_main_layers: usize,
    pub df_global_layers: usize,
    pub df_swa_layers: usize,
    pub kv_codec: KvCodecKind,
    pub block_size: usize,
    pub local_kv_heads: usize,
    pub head_dim: usize,
    pub df_local_kv_heads: usize,
    pub df_head_dim: usize,
    pub swa_window: usize,
    pub df_swa_window: usize,
    pub num_active_rings: usize,
    pub main_ring_blocks: usize,
    pub df_ring_blocks: usize,
    pub tail_blocks: usize,
    pub df_tail_blocks: usize,
    pub num_prefix_slots: usize,
    pub main_swa_ring_total_blocks: usize,
    pub main_swa_prefix_total_blocks: usize,
    pub df_swa_ring_total_blocks: usize,
    pub df_swa_prefix_total_blocks: usize,
    pub main_swa_fixed_bytes: usize,
    pub df_swa_fixed_bytes: usize,
    pub total_swa_fixed_bytes: usize,
    pub main_global_bytes_per_block: usize,
    pub df_global_bytes_per_block: usize,
    pub total_global_bytes_per_block: usize,
}

impl MuseGlimmerSwaLayout {
    /// Bytes per KV block (K + V payload + optional FP32 scales) for one layer.
    #[inline]
    pub const fn bytes_per_block_per_layer(
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        codec: KvCodecKind,
    ) -> usize {
        let bpe_x2 = match codec {
            KvCodecKind::Fp16 => 4,
            KvCodecKind::Int8PerTokenHead | KvCodecKind::Fp8E4m3 => 2,
            KvCodecKind::Nvfp4Planar | KvCodecKind::Tq4Nc => 1,
        };
        let has_scales = !matches!(codec, KvCodecKind::Fp16);
        let data = (block_size * local_kv_heads * head_dim * bpe_x2) / 2;
        let scale = if has_scales {
            block_size * local_kv_heads * 4
        } else {
            0
        };
        2 * (data + scale)
    }

    /// Exact number of blocks required to cover any unaligned live window `[pos - W, pos)`
    /// across all `pos % block_size` offsets: `ceil(W / block_size) + 1`.
    #[inline]
    pub const fn compute_tail_blocks(window: usize, block_size: usize) -> usize {
        if window == 0 || block_size == 0 {
            return 0;
        }
        window.div_ceil(block_size) + 1
    }

    /// Exact modulo-ring size covering `[pos - W, pos + max_chunk)` without same-chunk overwrite:
    /// `ceil((W + max_chunk) / block_size) + 1`.
    #[inline]
    pub const fn compute_main_ring_blocks(
        window: usize,
        max_chunk: usize,
        block_size: usize,
    ) -> usize {
        if window == 0 || block_size == 0 {
            return 0;
        }
        (window + max_chunk).div_ceil(block_size) + 1
    }

    /// Exact modulo-ring size for DFlash-2 SWA context KV.
    ///
    /// During prefill, `prefill_sync` only writes the newest `min(chunk, W)` tokens (`<= tail_blocks`).
    /// During speculative draft/verify/sync of width `k`, `[p - W + 1 ..= p + k]` spans at most
    /// `ceil((W + k) / block_size) + 1` blocks; adding +1 spare block guarantees zero wrap collision
    /// across all `p % block_size` alignments.
    #[inline]
    pub const fn compute_df_ring_blocks(
        df_window: usize,
        max_mtp_steps: usize,
        block_size: usize,
    ) -> usize {
        if df_window == 0 || block_size == 0 {
            return 0;
        }
        (df_window + max_mtp_steps).div_ceil(block_size) + 2
    }

    /// Canonical prefix checkpoint slot count for Muse-Glimmer SWA rings.
    #[inline]
    pub const fn default_prefix_slots(enable_prefix_cache: bool, swa_main_layers: usize) -> usize {
        if enable_prefix_cache && swa_main_layers > 0 {
            MUSE_GLIMMER_DEFAULT_PREFIX_SLOTS
        } else {
            0
        }
    }

    /// Probes `(global_main_layers, swa_main_layers, swa_window)` from `muse_glimmer_meta.json` or
    /// `config.json` in `pack_dir` / `model_dir`, falling back to Muse-Glimmer 1.5's canonical
    /// 3:1 iRoPE geometry (`num_layers / 4` global, `3/4` SWA-2048).
    pub fn probe_main_swa_geometry(
        pack_dir: &Path,
        model_dir: &Path,
        num_hidden_layers: usize,
    ) -> (usize, usize, usize) {
        let meta_path = pack_dir.join("muse_glimmer_meta.json");
        if let Ok(bytes) = fs::read(&meta_path)
            && let Ok(v) = serde_json::from_slice::<Value>(&bytes)
            && let Some(arr) = v.get("layer_is_sliding").and_then(Value::as_array)
            && arr.len() == num_hidden_layers
        {
            let swa = arr.iter().filter(|b| b.as_bool() == Some(true)).count();
            let global = num_hidden_layers.saturating_sub(swa);
            let win = v
                .get("sliding_window")
                .and_then(Value::as_u64)
                .map_or(2048, |x| x as usize);
            return if swa > 0 && win > 0 {
                (global, swa, win)
            } else {
                (num_hidden_layers, 0, 0)
            };
        }

        let cfg_path = model_dir.join("config.json");
        if let Ok(bytes) = fs::read(&cfg_path)
            && let Ok(root) = serde_json::from_slice::<Value>(&bytes)
        {
            let text = root.get("text_config").unwrap_or(&root);
            let win = text
                .get("sliding_window")
                .and_then(Value::as_u64)
                .map_or(2048, |x| x as usize);
            if let Some(arr) = text.get("layer_types").and_then(Value::as_array)
                && arr.len() == num_hidden_layers
            {
                let swa = arr
                    .iter()
                    .filter(|s| {
                        s.as_str()
                            .is_some_and(|t| t.contains("sliding") || t.contains("local"))
                    })
                    .count();
                let global = num_hidden_layers.saturating_sub(swa);
                return if swa > 0 && win > 0 {
                    (global, swa, win)
                } else {
                    (num_hidden_layers, 0, 0)
                };
            }
        }

        // Canonical Muse-Glimmer 1.5 iRoPE 3:1 fallback (52 layers -> 13 global + 39 SWA-2048).
        let global = (num_hidden_layers / 4).max(1);
        let swa = num_hidden_layers.saturating_sub(global);
        (global, swa, if swa > 0 { 2048 } else { 0 })
    }

    /// Resolves the complete, authoritative Muse-Glimmer SWA + Global KV cache geometry.
    #[allow(clippy::too_many_arguments)]
    pub const fn resolve(
        global_main_layers: usize,
        swa_main_layers: usize,
        df_num_layers: usize,
        df_swa_window: usize,
        kv_codec: KvCodecKind,
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        df_local_kv_heads: usize,
        df_head_dim: usize,
        swa_window: usize,
        max_chunk: usize,
        max_mtp_steps: usize,
        max_batch: usize,
        num_prefix_slots: usize,
    ) -> Self {
        let use_main_swa = swa_main_layers > 0 && swa_window > 0;
        let use_df_swa = use_main_swa && df_num_layers > 0 && df_swa_window > 0;
        let (eff_global_main, eff_swa_main) = if use_main_swa {
            (global_main_layers, swa_main_layers)
        } else {
            (global_main_layers + swa_main_layers, 0)
        };
        let (df_global_layers, df_swa_layers) = if use_df_swa {
            (0, df_num_layers)
        } else {
            (df_num_layers, 0)
        };

        let num_active_rings = max_batch + 2;
        let main_ring_blocks = if use_main_swa {
            Self::compute_main_ring_blocks(swa_window, max_chunk, block_size)
        } else {
            0
        };
        let tail_blocks = if use_main_swa {
            Self::compute_tail_blocks(swa_window, block_size)
        } else {
            0
        };
        let df_ring_blocks = if use_df_swa {
            Self::compute_df_ring_blocks(df_swa_window, max_mtp_steps, block_size)
        } else {
            0
        };
        let df_tail_blocks = if use_df_swa {
            Self::compute_tail_blocks(df_swa_window, block_size)
        } else {
            0
        };

        let eff_prefix_slots = if use_main_swa { num_prefix_slots } else { 0 };
        let main_swa_ring_total_blocks = if main_ring_blocks > 0 {
            (num_active_rings + 1) * main_ring_blocks + 1
        } else {
            0
        };
        let main_swa_prefix_total_blocks = if eff_prefix_slots > 0 && tail_blocks > 0 {
            eff_prefix_slots * tail_blocks + 1
        } else {
            0
        };
        let df_swa_ring_total_blocks = if df_ring_blocks > 0 {
            (num_active_rings + 1) * df_ring_blocks + 1
        } else {
            0
        };
        let df_swa_prefix_total_blocks = if eff_prefix_slots > 0 && df_tail_blocks > 0 {
            eff_prefix_slots * df_tail_blocks + 1
        } else {
            0
        };

        let main_bpb =
            Self::bytes_per_block_per_layer(block_size, local_kv_heads, head_dim, kv_codec);
        let df_bpb = if df_num_layers > 0 {
            Self::bytes_per_block_per_layer(block_size, df_local_kv_heads, df_head_dim, kv_codec)
        } else {
            0
        };

        let main_swa_fixed_bytes =
            eff_swa_main * (main_swa_ring_total_blocks + main_swa_prefix_total_blocks) * main_bpb;
        let df_swa_fixed_bytes =
            df_swa_layers * (df_swa_ring_total_blocks + df_swa_prefix_total_blocks) * df_bpb;
        let total_swa_fixed_bytes = main_swa_fixed_bytes + df_swa_fixed_bytes;

        let main_global_bytes_per_block = eff_global_main * main_bpb;
        let df_global_bytes_per_block = df_global_layers * df_bpb;
        let total_global_bytes_per_block = main_global_bytes_per_block + df_global_bytes_per_block;

        Self {
            global_main_layers: eff_global_main,
            swa_main_layers: eff_swa_main,
            df_global_layers,
            df_swa_layers,
            kv_codec,
            block_size,
            local_kv_heads,
            head_dim,
            df_local_kv_heads,
            df_head_dim,
            swa_window: if use_main_swa { swa_window } else { 0 },
            df_swa_window: if use_df_swa { df_swa_window } else { 0 },
            num_active_rings,
            main_ring_blocks,
            df_ring_blocks,
            tail_blocks,
            df_tail_blocks,
            num_prefix_slots: eff_prefix_slots,
            main_swa_ring_total_blocks,
            main_swa_prefix_total_blocks,
            df_swa_ring_total_blocks,
            df_swa_prefix_total_blocks,
            main_swa_fixed_bytes,
            df_swa_fixed_bytes,
            total_swa_fixed_bytes,
            main_global_bytes_per_block,
            df_global_bytes_per_block,
            total_global_bytes_per_block,
        }
    }
}

/// Computes `(eff_kv_bytes, swa_fixed_bytes, kv_block_bytes)` for `ModelFamily::MuseGlimmer`
/// inside `r80-plan::vram_budget`, keeping planner and `MuseGlimmerRank` in exact lockstep.
pub(crate) fn plan_muse_glimmer_swa_kv(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    pack_probe: Option<OnecwPackProbe>,
    mtp_steps: usize,
    prefill_chunk: usize,
    kv_cache_bytes: u64,
) -> (u64, u64, u64) {
    let pack_dir = if !config.pack_dir.as_os_str().is_empty() {
        config.pack_dir.as_path()
    } else {
        model_cfg.sources.pack_dir.as_path()
    };
    let (global_main, swa_main, swa_win) = MuseGlimmerSwaLayout::probe_main_swa_geometry(
        pack_dir,
        model_cfg.sources.model_dir.as_path(),
        model_cfg.num_hidden_layers,
    );
    let tp = config.tp_size.max(1);
    let local_kv_heads = (model_cfg.num_key_value_heads / tp).max(1);
    let (df_layers, df_local_kv, df_head_dim, df_win) = if mtp_steps > 0 {
        let (nl, nkv, hd) =
            pack_probe
                .and_then(|p| p.df_kv_geom)
                .unwrap_or((5, 8, model_cfg.head_dim));
        let w = pack_probe.and_then(|p| p.df_sliding_window).unwrap_or(0) as usize;
        (nl, (nkv / tp).max(1), hd, w)
    } else {
        (0, 0, 0, 0)
    };
    let num_prefix_slots =
        MuseGlimmerSwaLayout::default_prefix_slots(config.enable_prefix_cache, swa_main);
    let layout = MuseGlimmerSwaLayout::resolve(
        global_main,
        swa_main,
        df_layers,
        df_win,
        config.kv_codec,
        config.block_size.max(1),
        local_kv_heads,
        model_cfg.head_dim,
        df_local_kv,
        df_head_dim,
        swa_win,
        prefill_chunk.max(mtp_steps + 1),
        mtp_steps.min(15),
        config.max_concurrency.clamp(1, 64),
        num_prefix_slots,
    );
    let mib = 1024u64 * 1024u64;
    let swa_fixed = layout.total_swa_fixed_bytes as u64;
    // Account once for vision scratch reserve (512 MiB), DFlash-2 runtime scratch + RoPE table,
    // and CUDA Graph pool headroom so `plan_budget` matches post-load `live_budget`.
    let extra_scratch = 512 * mib
        + if df_layers > 0 { 1152 * mib } else { 0 }
        + if config.enable_cudagraph {
            if mtp_steps > 0 { 1024 * mib } else { 512 * mib }
        } else {
            256 * mib
        };
    let eff_kv = kv_cache_bytes.saturating_sub(swa_fixed.saturating_add(extra_scratch));
    (
        eff_kv,
        swa_fixed,
        (layout.total_global_bytes_per_block as u64).max(1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_glimmer_swa_layout_fp16_tp2_reclaims_75pct_plus_per_block_vram() {
        let l = MuseGlimmerSwaLayout::resolve(
            13,
            39,
            5,
            2048,
            KvCodecKind::Fp16,
            16,
            1,
            128,
            4,
            128,
            2048,
            2048,
            15,
            16,
            24,
        );
        assert_eq!(l.global_main_layers, 13);
        assert_eq!(l.swa_main_layers, 39);
        assert_eq!(l.df_global_layers, 0);
        assert_eq!(l.df_swa_layers, 5);
        assert_eq!(l.tail_blocks, 129);
        assert_eq!(l.df_tail_blocks, 129);
        assert_eq!(l.main_ring_blocks, 257);
        assert_eq!(l.df_ring_blocks, 131);
        // 13 global layers x 1 head x 128 x 2 (K+V) x 2B x 16 tok = 104 KiB/block
        assert_eq!(l.total_global_bytes_per_block, 13 * 8_192);
        // Full 52 main + 5 DFlash-2 (4 heads) would be 576 KiB/block (>5.5x larger!).
        assert_eq!(52 * 8_192 + 5 * 32_768, 589_824);
        assert!(l.total_global_bytes_per_block * 5 < 589_824);
        // Fixed SWA (19 active rings + 24 prefix snapshots) fits cleanly under 3.3 GiB.
        assert!(l.total_swa_fixed_bytes < 3_500_000_000);
    }

    #[test]
    fn muse_glimmer_swa_layout_falls_back_cleanly_when_df_has_no_sliding_window() {
        let l = MuseGlimmerSwaLayout::resolve(
            13,
            39,
            5,
            0,
            KvCodecKind::Fp16,
            16,
            1,
            128,
            4,
            128,
            2048,
            2048,
            7,
            8,
            16,
        );
        assert_eq!(l.df_global_layers, 5);
        assert_eq!(l.df_swa_layers, 0);
        assert_eq!(l.df_swa_fixed_bytes, 0);
        assert_eq!(l.total_global_bytes_per_block, 13 * 8_192 + 5 * 32_768);
    }
}
