// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Speculative drafter presence detection and Axis-5 routing consistency.

use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};

use super::{AccelDecision, SpecAccelPolicy};

const ONECW_MAGIC: &[u8; 8] = b"1CW00001";
const ONECW_VERSION: u32 = 1;
const ONECW_HEADER_BYTES: u32 = 80;
const MAX_ONECW_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Deserialize)]
struct MinimalOnecwManifest {
    #[serde(default)]
    arena_bytes: u64,
    #[serde(default)]
    start_layer: usize,
    #[serde(default)]
    end_layer: usize,
    #[serde(default)]
    tensors: Vec<MinimalTensorMeta>,
}

#[derive(Deserialize)]
struct MinimalTensorMeta {
    name: String,
    #[serde(default)]
    offset: u64,
    #[serde(default)]
    nbytes: u64,
    #[serde(default)]
    dtype: String,
    #[serde(default)]
    layout: String,
}

/// Resolved speculative drafter availability from `.1cw` manifests, pack metadata, model config,
/// and sidecars.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrafterPresence {
    pub(crate) has_dflash2: bool,
    pub(crate) has_dflash2_selector: bool,
    pub(crate) has_mtp: bool,
    pub(crate) has_dspark: bool,
}

/// Read-only `.1cw` manifest summary from `rank0.1cw` used by both speculative routing and
/// accurate pre-load VRAM budgeting without loading weights onto GPUs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct OnecwPackProbe {
    pub(crate) drafters: DrafterPresence,
    pub(crate) arena_bytes: u64,
    /// First layer of the pack and the one behind its last.
    pub(crate) layers: (usize, usize),
    pub(crate) dspark_arena_bytes: u64,
    pub(crate) use_hc: bool,
    pub(crate) has_qsa_indexer: bool,
    pub(crate) mtp_kv_layers: usize,
    pub(crate) has_raw_nvfp4_moe: bool,
    pub(crate) has_fp8_block_moe: bool,
    pub(crate) has_sm8_dense: bool,
    /// Optional `(df_num_layers, df_kv_heads_total, df_head_dim)` read from `dflash2.config_meta`.
    pub(crate) df_kv_geom: Option<(usize, usize, usize)>,
    /// Optional DFlash2 sliding window (`meta[10]`) read from `dflash2.config_meta` when >= 44 B.
    pub(crate) df_sliding_window: Option<i32>,
}

impl OnecwPackProbe {
    #[inline]
    pub(crate) const fn effective_weights_bytes(self, mtp_steps: usize) -> u64 {
        if mtp_steps > 0 {
            self.arena_bytes.saturating_add(self.dspark_arena_bytes)
        } else {
            self.arena_bytes
        }
    }
}

/// Inspects `rank0.1cw`'s 80-byte fixed header + JSON manifest when present to detect actual
/// packed speculative drafter weights, exact rank-0 arena size, and structural features without
/// requiring `pack_meta.json` or depending on `r80-weights`.
pub(crate) fn probe_onecw_pack(pack_dir: &Path) -> Option<OnecwPackProbe> {
    if pack_dir.as_os_str().is_empty() {
        return None;
    }
    let mut file = fs::File::open(pack_dir.join("rank0.1cw")).ok()?;
    let mut hdr = [0u8; 80];
    file.read_exact(&mut hdr).ok()?;
    if &hdr[0..8] != ONECW_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let header_bytes = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    if version != ONECW_VERSION || header_bytes != ONECW_HEADER_BYTES {
        return None;
    }
    let manifest_offset = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let manifest_bytes = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    let data_offset = u64::from_le_bytes([
        hdr[32], hdr[33], hdr[34], hdr[35], hdr[36], hdr[37], hdr[38], hdr[39],
    ]);
    if manifest_bytes == 0 || manifest_bytes > MAX_ONECW_MANIFEST_BYTES {
        return None;
    }
    file.seek(SeekFrom::Start(manifest_offset)).ok()?;
    let mut buf = vec![0u8; manifest_bytes as usize];
    file.read_exact(&mut buf).ok()?;
    let manifest: MinimalOnecwManifest = serde_json::from_slice(&buf).ok()?;

    let mut has_df_meta = false;
    let mut df_meta_span: Option<(u64, u64)> = None;
    let mut has_df_fc = false;
    let mut has_sel_hp = false;
    let mut has_sel_pred = false;
    let mut has_sel_succ = false;
    let mut has_mtp_fc = false;
    let mut has_dspark_meta = false;
    let mut use_hc = false;
    let mut has_qsa_indexer = false;
    let mut mtp_layer_mask: u16 = 0;
    let mut has_raw_nvfp4_moe = false;
    let mut has_fp8_block_moe = false;
    let mut has_sm8_dense = false;
    for t in &manifest.tensors {
        let name = t.name.as_str();
        match name {
            "dflash2.meta" | "dflash2.config_meta" => {
                has_df_meta = true;
                if t.nbytes >= 24 && (df_meta_span.is_none() || name == "dflash2.config_meta") {
                    df_meta_span = Some((t.offset, t.nbytes));
                }
            }
            "dflash2.fc.weight" | "dflash2.fc.weight_packed" | "dflash2.fc.qweight" => {
                has_df_fc = true;
            }
            "dflash2.candidate_selector.hidden_projection.weight" => has_sel_hp = true,
            "dflash2.candidate_selector.predecessor_codebook" => has_sel_pred = true,
            "dflash2.candidate_selector.successor_codebook" => has_sel_succ = true,
            "mtp.fc.weight"
            | "mtp.fc.weight_packed"
            | "mtp.fc.qweight"
            | "mtp.fc_embedding.weight"
            | "mtp.fc_embedding.weight_packed"
            | "mtp.fc_embedding.qweight"
            | "mtp.pre_projection.weight"
            | "mtp.pre_projection.weight_packed"
            | "mtp.pre_projection.qweight"
            | "mtp.eh_proj.weight"
            | "mtp.eh_proj.weight_packed"
            | "mtp.eh_proj.qweight" => {
                has_mtp_fc = true;
            }
            "dspark.config_meta" => has_dspark_meta = true,
            "hyper_connection_mixer.hc_norm.weight" => use_hc = true,
            _ => {}
        }
        if name.contains(".indexer.index_qk_proj.")
            || name.contains(".indexer.k_proj.")
            || name.contains(".indexer.wk.")
        {
            has_qsa_indexer = true;
        }
        if let Some(rest) = name.strip_prefix("mtp.layers.")
            && let Some((idx_str, suffix)) = rest.split_once('.')
            && matches!(
                suffix,
                "self_attn.q_proj.weight"
                    | "self_attn.q_proj.weight_packed"
                    | "self_attn.q_proj.qweight"
            )
            && let Ok(idx) = idx_str.parse::<usize>()
            && idx < 16
        {
            mtp_layer_mask |= 1u16 << idx;
        }
        if name.ends_with(".experts.w13.weight_packed")
            && t.layout.eq_ignore_ascii_case("nvfp4_raw")
        {
            has_raw_nvfp4_moe = true;
        }
        if name.ends_with(".experts.w13.weight")
            && t.dtype.eq_ignore_ascii_case("fp8_e4m3")
            && t.layout.eq_ignore_ascii_case("fp8_block32")
        {
            has_fp8_block_moe = true;
        }
        if t.layout.eq_ignore_ascii_case("sm8_g128") {
            has_sm8_dense = true;
        }
    }
    let has_dflash2 = has_df_meta && has_df_fc;
    let (df_kv_geom, df_sliding_window) = if has_dflash2
        && let Some((off, nbytes)) = df_meta_span
        && let Some(pos) = data_offset.checked_add(off)
    {
        let read_len = (nbytes as usize).min(44);
        let mut raw = [0u8; 44];
        if read_len >= 24
            && file.seek(SeekFrom::Start(pos)).is_ok()
            && file.read_exact(&mut raw[..read_len]).is_ok()
        {
            let r = |i: usize| i32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]);
            let (layers, kv_heads, head_dim) = (r(0), r(16), r(20));
            let geom = if layers > 0 && kv_heads > 0 && head_dim > 0 {
                Some((layers as usize, kv_heads as usize, head_dim as usize))
            } else {
                None
            };
            let win = (read_len >= 44).then(|| r(40)).filter(|&w| w > 0);
            (geom, win)
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    let mtp_kv_layers = mtp_layer_mask.trailing_ones() as usize;
    let dspark_arena_bytes = if has_dspark_meta {
        0
    } else {
        locate_dspark_sidecar_dir(pack_dir)
            .and_then(|d| probe_rank_arena(&d, 0))
            .unwrap_or(0)
    };
    Some(OnecwPackProbe {
        drafters: DrafterPresence {
            has_dflash2,
            has_dflash2_selector: has_dflash2 && has_sel_hp && has_sel_pred && has_sel_succ,
            has_mtp: has_mtp_fc,
            has_dspark: has_dspark_meta,
        },
        arena_bytes: manifest.arena_bytes,
        layers: (manifest.start_layer, manifest.end_layer),
        dspark_arena_bytes,
        use_hc,
        has_qsa_indexer,
        mtp_kv_layers,
        has_raw_nvfp4_moe,
        has_fp8_block_moe,
        has_sm8_dense,
        df_kv_geom,
        df_sliding_window,
    })
}

pub(crate) fn probe_onecw_drafters(pack_dir: &Path) -> Option<DrafterPresence> {
    probe_onecw_pack(pack_dir).map(|p| p.drafters)
}

/// Canonical DFlash2 presence check shared by `ModelConfig::load`, `onecat plan`, `bench`,
/// `serve`, and `OnecatEngine::start`. Prefers the actual `rank0.1cw` tensor manifest when
/// present so legacy packs lacking `pack_meta.json` (or carrying partial/stale metadata) always
/// match runtime loading.
pub fn pack_has_dflash2(pack_dir: &Path) -> bool {
    if let Some(p) = probe_onecw_drafters(pack_dir) {
        return p.has_dflash2;
    }
    ModelConfig::pack_metadata(pack_dir)
        .and_then(|meta| meta.get("has_dflash2").and_then(Value::as_bool))
        .unwrap_or(false)
}

/// Resolves whether DFlash2, native/standalone MTP, or DSpark weights are actually present
/// for this model/pack so planning manifests match runtime routing without model-name guessing.
pub(crate) fn resolve_drafter_presence(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
) -> DrafterPresence {
    let pack_dir = if !config.pack_dir.as_os_str().is_empty() {
        config.pack_dir.as_path()
    } else {
        model_cfg.sources.pack_dir.as_path()
    };
    let onecw = probe_onecw_drafters(pack_dir);
    let pack_meta = ModelConfig::pack_metadata(pack_dir);
    let meta_has_dflash2 = pack_meta
        .as_ref()
        .and_then(|m| m.get("has_dflash2"))
        .and_then(Value::as_bool);
    let meta_has_mtp = pack_meta
        .as_ref()
        .and_then(|m| m.get("has_mtp"))
        .and_then(Value::as_bool);
    let meta_has_dspark = pack_meta
        .as_ref()
        .and_then(|m| m.get("has_dspark"))
        .and_then(Value::as_bool);

    let has_dflash2 = if let Some(p) = onecw {
        model_cfg.has_dflash2 || p.has_dflash2
    } else {
        model_cfg.has_dflash2 || meta_has_dflash2.unwrap_or(false)
    };
    let has_mtp = if let Some(p) = onecw {
        p.has_mtp
    } else {
        meta_has_mtp.unwrap_or_else(|| {
            model_cfg.mtp_num_hidden_layers > 0 || config_has_num_mtp_layers(config, model_cfg)
        })
    };
    let has_dspark = match model_cfg.family {
        ModelFamily::DeepseekV41 => {
            if let Some(v) = meta_has_dspark {
                v
            } else if onecw.is_some()
                || (!pack_dir.as_os_str().is_empty()
                    && (pack_dir.join("rank0.1cw").is_file()
                        || pack_dir.join("stage_info.json").is_file()))
            {
                onecw.is_some_and(|p| p.has_dspark) || has_dspark_sidecar(pack_dir)
            } else {
                true
            }
        }
        ModelFamily::Inkling2 => {
            if let Some(p) = onecw {
                p.has_dspark
            } else {
                meta_has_dspark.unwrap_or(model_cfg.mtp_num_hidden_layers > 0)
            }
        }
        _ => onecw.map_or_else(|| meta_has_dspark.unwrap_or(false), |p| p.has_dspark),
    };

    DrafterPresence {
        has_dflash2,
        has_dflash2_selector: onecw.is_some_and(|p| p.has_dflash2_selector),
        has_mtp,
        has_dspark,
    }
}

fn config_has_num_mtp_layers(config: &EngineConfig, model_cfg: &ModelConfig) -> bool {
    let model_dir = if !config.model_path.as_os_str().is_empty() {
        config.model_path.as_path()
    } else {
        model_cfg.sources.model_dir.as_path()
    };
    if model_dir.as_os_str().is_empty() {
        return false;
    }
    let Ok(raw) = fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    let text = root.get("text_config").unwrap_or(&root);
    text.get("num_mtp_layers")
        .or_else(|| root.get("num_mtp_layers"))
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 0)
}

fn locate_dspark_sidecar_dir(pack_dir: &Path) -> Option<std::path::PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from);
    let candidates = [
        explicit,
        Some(pack_dir.join("dspark")),
        Some(pack_dir.join("dsv41_dspark")),
        pack_dir.parent().map(|p| p.join("dspark")),
        pack_dir.parent().map(|p| p.join("dsv41_dspark")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|d| d.join("rank0.1cw").is_file())
}

fn has_dspark_sidecar(pack_dir: &Path) -> bool {
    locate_dspark_sidecar_dir(pack_dir).is_some()
}

/// Bytes that the pack of one rank takes on its card.
pub(crate) fn probe_rank_arena(pack_dir: &Path, rank: usize) -> Option<u64> {
    let mut file = fs::File::open(pack_dir.join(format!("rank{rank}.1cw"))).ok()?;
    let mut hdr = [0u8; 80];
    file.read_exact(&mut hdr).ok()?;
    if &hdr[0..8] != ONECW_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let header_bytes = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    if version != ONECW_VERSION || header_bytes != ONECW_HEADER_BYTES {
        return None;
    }
    let manifest_offset = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let manifest_bytes = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    if manifest_bytes == 0 || manifest_bytes > MAX_ONECW_MANIFEST_BYTES {
        return None;
    }
    file.seek(SeekFrom::Start(manifest_offset)).ok()?;
    let mut buf = vec![0u8; manifest_bytes as usize];
    file.read_exact(&mut buf).ok()?;
    let manifest: MinimalOnecwManifest = serde_json::from_slice(&buf).ok()?;
    Some(manifest.arena_bytes)
}

/// Returns true iff adaptive dynamic-K speculative scheduling is active for width `k`.
#[inline]
pub(crate) fn spec_dynamic_active(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    k: usize,
) -> bool {
    config.spec_dynamic && model_cfg.family.supports_dynamic_k() && k > 1
}

fn spec_mode_label(config: &EngineConfig, model_cfg: &ModelConfig, k: usize) -> String {
    if spec_dynamic_active(config, model_cfg, k) {
        format!("dynamic K<={k}")
    } else {
        format!("fixed K={k}")
    }
}

/// Resolves Axis 5 (`SpecAccelPolicy` and effective draft steps) strictly from actual drafter
/// presence and runtime precedence (DFlash2 > native MTP > none/N-gram where supported).
pub(crate) fn resolve_spec(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    is_llama_qwen: bool,
    drafter: DrafterPresence,
) -> (AccelDecision<SpecAccelPolicy>, usize) {
    if config.mtp_steps == 0 {
        return (
            AccelDecision::fallback(
                SpecAccelPolicy::None,
                "disabled by EngineConfig (mtp_steps=0)",
            ),
            0,
        );
    }
    let k = config.mtp_steps.min(15);
    let n_layers = model_cfg.num_hidden_layers;
    match model_cfg.family {
        ModelFamily::Qwen4Moe => {
            if drafter.has_dflash2 {
                let mode = spec_mode_label(config, model_cfg, k);
                let verify = if n_layers > 1 {
                    format!(
                        "zero-bubble split L0/L1-{} ({n_layers}L) verify",
                        n_layers - 1
                    )
                } else {
                    format!("{n_layers}L target verify")
                };
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DFlash2Parallel,
                        format!("DFlash2-{k} ({mode}) parallel block draft + {verify}"),
                    ),
                    k,
                )
            } else if drafter.has_mtp {
                let mk = k.min(5);
                let mode = spec_mode_label(config, model_cfg, mk);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::MtpAutoregressive,
                        format!(
                            "native MTP-{mk} ({mode}) autoregressive draft + {n_layers}L target verify"
                        ),
                    ),
                    mk,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DFlash2 or MTP drafter weights present in model/pack",
                    ),
                    0,
                )
            }
        }
        ModelFamily::Qwen35Dense if !is_llama_qwen => {
            if drafter.has_dflash2 {
                let mode = spec_mode_label(config, model_cfg, k);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DFlash2Parallel,
                        format!(
                            "DFlash2-{k} ({mode}) parallel block draft + {n_layers}L target verify"
                        ),
                    ),
                    k,
                )
            } else if drafter.has_mtp {
                let mode = spec_mode_label(config, model_cfg, k);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::MtpAutoregressive,
                        format!(
                            "native MTP-{k} ({mode}) autoregressive draft + 3-in-1 GDN verify ({n_layers}L)"
                        ),
                    ),
                    k,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DFlash2 or MTP drafter weights present in model/pack",
                    ),
                    0,
                )
            }
        }
        ModelFamily::DeepseekV41 => {
            if drafter.has_dspark {
                let dk = k.min(5);
                let mode = spec_mode_label(config, model_cfg, dk);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DSparkMarkov,
                        format!(
                            "DSpark-{dk} ({mode}) + persistent 5-step BF16 Markov drafter ({n_layers}L)"
                        ),
                    ),
                    dk,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DSpark5 sidecar drafter pack present",
                    ),
                    0,
                )
            }
        }
        ModelFamily::Gemma4 if drafter.has_mtp => {
            let mk = k.min(5);
            let mode = spec_mode_label(config, model_cfg, mk);
            (
                AccelDecision::active(
                    SpecAccelPolicy::MtpAutoregressive,
                    format!(
                        "Q-only MTP-{mk} ({mode}) autoregressive draft reusing {n_layers}L backbone KV caches"
                    ),
                ),
                mk,
            )
        }
        ModelFamily::Inkling2 if drafter.has_dspark => {
            let mode = spec_mode_label(config, model_cfg, k);
            (
                AccelDecision::active(
                    SpecAccelPolicy::DSparkMarkov,
                    format!(
                        "DSpark-{k} ({mode}) parallel block draft + recurrent Markov head ({n_layers}L)"
                    ),
                ),
                k,
            )
        }
        ModelFamily::Mistral5 => {
            if drafter.has_dflash2 {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "Mistral 5 uses built-in MTP3 and does not yet support external DFlash2 drafters",
                    ),
                    0,
                )
            } else if drafter.has_mtp {
                let max_depth = if model_cfg.mtp_depth > 0 {
                    model_cfg.mtp_depth
                } else {
                    3
                };
                let mk = k.min(max_depth).min(5);
                let mode = spec_mode_label(config, model_cfg, mk);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::MtpAutoregressive,
                        format!(
                            "Mistral5 MTP-{mk} ({mode}, 1L depth={max_depth}) autoregressive draft + {n_layers}L verify"
                        ),
                    ),
                    mk,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no built-in MTP drafter weights present in model/pack",
                    ),
                    0,
                )
            }
        }
        // The last stage of a pipeline drafts. Only the start of the engine tells the others whether it
        // found a drafter, and then `EngineStats::mtp_steps` is not zero.
        ModelFamily::GlmLoop if config.pp_stage + 1 < config.pp_size => {
            let mode = spec_mode_label(config, model_cfg, k);
            (
                AccelDecision::active(
                    SpecAccelPolicy::DFlash2Parallel,
                    format!("DFlash2-{k} ({mode}) parallel block draft on the last stage"),
                ),
                k,
            )
        }
        ModelFamily::MuseGlimmer | ModelFamily::GlmLoop => {
            if drafter.has_dflash2 {
                let mode = spec_mode_label(config, model_cfg, k);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DFlash2Parallel,
                        format!("DFlash2-{k} ({mode}) parallel block draft + {n_layers}L verify"),
                    ),
                    k,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DFlash2 sidecar drafter weights present in model/pack",
                    ),
                    0,
                )
            }
        }
        ModelFamily::Inkling2 | ModelFamily::Qwen35Dense | ModelFamily::Gemma4 => {
            let mode = spec_mode_label(config, model_cfg, k);
            (
                AccelDecision::active(
                    SpecAccelPolicy::NgramLookup,
                    format!(
                        "model-free N-gram prompt-lookup speculative drafter ({mode}, 0 extra VRAM)"
                    ),
                ),
                k,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_minimal_onecw(path: &Path, arena_bytes: u64) {
        let manifest = format!("{{\"arena_bytes\":{arena_bytes},\"tensors\":[]}}");
        let manifest_bytes = manifest.as_bytes();
        let mut buf = Vec::with_capacity(80 + manifest_bytes.len());
        buf.extend_from_slice(ONECW_MAGIC);
        buf.extend_from_slice(&ONECW_VERSION.to_le_bytes());
        buf.extend_from_slice(&ONECW_HEADER_BYTES.to_le_bytes());
        buf.extend_from_slice(&80u64.to_le_bytes());
        buf.extend_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&((80 + manifest_bytes.len()) as u64).to_le_bytes());
        buf.resize(80, 0);
        buf.extend_from_slice(manifest_bytes);
        fs::write(path, buf).unwrap();
    }

    #[test]
    fn a_stage_before_the_drafter_leaves_room_for_the_last_ones_word() {
        let released = crate::glm_loop_config::tests::released();
        let model = ModelConfig::from_json_value(&released).unwrap();
        let spec = |pp_stage, mtp_steps| {
            let config = EngineConfig {
                pp_size: 2,
                pp_stage,
                mtp_steps,
                ..EngineConfig::default()
            };
            let nothing = DrafterPresence::default();
            let (spec, steps) = resolve_spec(&config, &model, false, nothing);
            (spec.active, spec.policy.method(), steps)
        };
        assert_eq!(spec(0, 7), (true, Some("dflash2"), 7));
        assert_eq!(spec(1, 7), (false, None, 0));
        assert_eq!(spec(0, 0), (false, None, 0));
    }

    #[test]
    fn probe_onecw_pack_includes_dspark_sidecar_arena_bytes() {
        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("onecat_probe_dspark_{uniq}"));
        let dspark = root.join("dsv41_dspark");
        fs::create_dir_all(&dspark).unwrap();
        write_minimal_onecw(&root.join("rank0.1cw"), 71_000_000_000);
        write_minimal_onecw(&dspark.join("rank0.1cw"), 2_600_000_000);

        let probe = probe_onecw_pack(&root).unwrap();
        assert_eq!(probe.arena_bytes, 71_000_000_000);
        assert_eq!(probe.dspark_arena_bytes, 2_600_000_000);
        assert!(has_dspark_sidecar(&root));

        let _ = fs::remove_dir_all(&root);
    }
}
