// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Pure-Rust Muse-Glimmer 1.5 Vision Tower + Adapter + Projection `.1cw` Packer.
//
// Dequantizes mixed-precision ViT weights (MXFP8 attn/fc2, NVFP4 fc1, BF16 norms/embed/adapter/proj)
// to clean FP16 in Phase 1 (replicated, deduped on disk across TP shards):
//   - `vision.patch_embedding.weight`         [H, 3*T*P*P] FP16 (permuted `[O,T,C,P,P] -> [O,C,T,P,P]`)
//   - `vision.position_embedding_table.weight`[G*G, H]     FP16
//   - `vision.ln_pre.{weight,bias}`, `vision.ln_post.{weight,bias}` [H] FP16
//   - `vision.layers.{l}.{norm1,norm2}.{weight,bias}`               [H] FP16
//   - `vision.layers.{l}.attn.qkv.{weight,bias}`                    [3*H, H] / [3*H] FP16 (fused)
//   - `vision.layers.{l}.attn.proj.{weight,bias}`                   [H, H] / [H]     FP16
//   - `vision.layers.{l}.mlp.fc1.{weight,bias}`                     [I, H] / [I]     FP16
//   - `vision.layers.{l}.mlp.fc2.{weight,bias}`                     [H, I] / [H]     FP16
//   - `vision.adapter.fc1.weight`             [A, H*m*m]   FP16 (columns permuted `[c,sub] -> [sub,c]`)
//   - `vision.adapter.fc2.weight`             [A, A]       FP16
//   - `vision.projection.weight`              [text_H, A]  FP16
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::fs;
use std::path::Path;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::hf_linear::{LinearFmt, detect_linear_fmt, resolve_nvfp4_keys};
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{bytes_to_fp16, dequant_mxfp8_to_fp16, dequant_nvfp4_to_fp16};
use crate::source::{SourceDtype, WeightSource};

use super::{emit_rep_fp16_all, emit_rep_raw_all};

const PATCH_EMB_KEY: &str = "model.vision_tower.patch_embedder.patch_embedding.weight";
const POS_EMB_KEY: &str = "model.vision_tower.patch_embedder.position_embedding_table.weight";

/// Serialized vision tower metadata nested inside `muse_glimmer.meta_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerVisionPackMeta {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub window_size: usize,
    pub pos_embed_grid_size: usize,
    pub adapter_hidden_size: usize,
    pub text_hidden_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f64,
    pub use_ij_pos_encoding: bool,
    pub max_image_tokens: usize,
    pub layer_is_full_attention: Vec<bool>,
}

/// Detects Muse-Glimmer vision weights and resolves `MuseGlimmerVisionPackMeta` from `config.json`,
/// optional `processor_config.json`, and checkpoint tensor shapes.
pub(super) fn resolve_vision_meta(
    root: &Value,
    model_dir: &Path,
    src: &dyn WeightSource,
) -> Result<Option<MuseGlimmerVisionPackMeta>> {
    let Some(pe_meta) = src.meta(PATCH_EMB_KEY) else {
        return Ok(None);
    };
    if pe_meta.shape.len() != 2 {
        bail!("expected 2D '{PATCH_EMB_KEY}', got {:?}", pe_meta.shape);
    }
    let vc = root.get("vision_config");
    let opt_u = |k: &str| {
        vc.and_then(|v| v.get(k))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
    };
    let opt_f = |k: &str, d: f64| {
        vc.and_then(|v| v.get(k))
            .and_then(Value::as_f64)
            .unwrap_or(d)
    };

    let hidden_size = opt_u("hidden_size").unwrap_or(pe_meta.shape[0]);
    if hidden_size != pe_meta.shape[0] {
        bail!(
            "vision_config.hidden_size={hidden_size} != patch_embedding rows {}",
            pe_meta.shape[0]
        );
    }
    let num_hidden_layers = (0usize..)
        .take_while(|l| {
            src.meta(&format!("model.vision_tower.layers.{l}.norm1.weight"))
                .is_some()
        })
        .count();
    if num_hidden_layers == 0 {
        bail!(
            "found '{PATCH_EMB_KEY}' but zero 'model.vision_tower.layers.*.norm1.weight' tensors"
        );
    }
    let num_attention_heads = opt_u("num_attention_heads").unwrap_or(16);
    if num_attention_heads == 0 || !hidden_size.is_multiple_of(num_attention_heads) {
        bail!(
            "vision hidden_size={hidden_size} not divisible by num_attention_heads={num_attention_heads}"
        );
    }
    let head_dim = hidden_size / num_attention_heads;
    let patch_size = opt_u("patch_size").unwrap_or(14);
    let temporal_patch_size = opt_u("temporal_patch_size").unwrap_or(2);
    let expected_patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    if pe_meta.shape[1] != expected_patch_dim {
        bail!(
            "'{PATCH_EMB_KEY}' cols {} != expected 3*{temporal_patch_size}*{patch_size}^2={expected_patch_dim}",
            pe_meta.shape[1]
        );
    }
    let merge_size = opt_u("adapter_merge_size")
        .or_else(|| opt_u("spatial_merge_size"))
        .or_else(|| opt_u("downsample_ratio"))
        .unwrap_or(2);
    let window_size = opt_u("window_size").unwrap_or(32);

    let pos_meta = src
        .meta(POS_EMB_KEY)
        .ok_or_else(|| anyhow::anyhow!("missing '{POS_EMB_KEY}'"))?;
    if pos_meta.shape.len() != 2 || pos_meta.shape[1] != hidden_size {
        bail!("unexpected '{POS_EMB_KEY}' shape {:?}", pos_meta.shape);
    }
    let pos_embed_grid_size = isqrt_exact(pos_meta.shape[0]).ok_or_else(|| {
        anyhow::anyhow!(
            "'{POS_EMB_KEY}' rows {} is not a perfect square",
            pos_meta.shape[0]
        )
    })?;

    let fc1_meta = src
        .meta("model.vision_tower.layers.0.mlp.fc1.weight")
        .ok_or_else(|| anyhow::anyhow!("missing vision layer 0 mlp.fc1.weight"))?;
    let intermediate_size = opt_u("intermediate_size").unwrap_or(fc1_meta.shape[0]);

    let ad2_meta = src
        .meta("model.vision_adapter.fc2.weight")
        .ok_or_else(|| anyhow::anyhow!("missing 'model.vision_adapter.fc2.weight'"))?;
    let adapter_hidden_size = ad2_meta.shape[0];
    let proj_meta = src
        .meta("model.vision_projection.weight")
        .ok_or_else(|| anyhow::anyhow!("missing 'model.vision_projection.weight'"))?;
    let text_hidden_size = proj_meta.shape[0];

    let layer_norm_eps = opt_f("layer_norm_eps", 1e-5) as f32;
    let rope_theta = vc
        .and_then(|v| v.get("rope_parameters").and_then(|r| r.get("rope_theta")))
        .or_else(|| vc.and_then(|v| v.get("rope_theta")))
        .and_then(Value::as_f64)
        .unwrap_or(10_000.0);
    let use_ij_pos_encoding = vc
        .and_then(|v| v.get("use_ij_pos_encoding"))
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let max_image_tokens = read_max_image_tokens(model_dir, vc).unwrap_or(4096);
    let layer_is_full_attention = match vc
        .and_then(|v| v.get("layer_types"))
        .and_then(Value::as_array)
    {
        Some(arr) if arr.len() == num_hidden_layers => arr
            .iter()
            .map(|v| v.as_str() == Some("full_attention"))
            .collect(),
        _ => (0..num_hidden_layers)
            .map(|i| (i + 1) % 4 == 0 || i + 1 == num_hidden_layers)
            .collect(),
    };

    Ok(Some(MuseGlimmerVisionPackMeta {
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        head_dim,
        patch_size,
        temporal_patch_size,
        merge_size,
        window_size,
        pos_embed_grid_size,
        adapter_hidden_size,
        text_hidden_size,
        layer_norm_eps,
        rope_theta,
        use_ij_pos_encoding,
        max_image_tokens,
        layer_is_full_attention,
    }))
}

/// Permutes `patch_embedding.weight` `[out_h, T*3*P*P]` FP16 bytes from HuggingFace
/// `[out_h, T, C=3, P, P]` to `[out_h, C=3, T, P, P]` so `onecat_vision_normalize_patchify_fp16`
/// (`dst_channel_first=true`, `pixels_per_patch = T*P*P`) is an exact 0-ULP algebraic identity.
pub(crate) fn permute_patch_embed_tc_to_ct_fp16(
    src_fp16: &[u8],
    out_h: usize,
    t: usize,
    p2: usize,
) -> Result<Vec<u8>> {
    let row_elems = 3usize
        .checked_mul(t)
        .and_then(|v| v.checked_mul(p2))
        .ok_or_else(|| anyhow::anyhow!("patch_embedding row_elems overflow"))?;
    let expected = out_h
        .checked_mul(row_elems)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("patch_embedding byte size overflow"))?;
    if src_fp16.len() != expected {
        bail!(
            "patch_embedding FP16 len {} != expected {expected}",
            src_fp16.len()
        );
    }
    if t <= 1 {
        return Ok(src_fp16.to_vec());
    }
    let chunk_bytes = p2 * 2;
    let row_bytes = row_elems * 2;
    let mut dst = vec![0u8; expected];
    for r in 0..out_h {
        let s_row = &src_fp16[r * row_bytes..(r + 1) * row_bytes];
        let d_row = &mut dst[r * row_bytes..(r + 1) * row_bytes];
        for ti in 0..t {
            for c in 0..3 {
                let s_off = (ti * 3 + c) * chunk_bytes;
                let d_off = (c * t + ti) * chunk_bytes;
                d_row[d_off..d_off + chunk_bytes]
                    .copy_from_slice(&s_row[s_off..s_off + chunk_bytes]);
            }
        }
    }
    Ok(dst)
}

/// Permutes `vision_adapter.fc1.weight` `[out_h, H*m*m]` FP16 bytes from PyTorch pixel-shuffle
/// column order `[c, sub]` (`c * m2 + sub`) to `onecat_vision_spatial_merge_fp16` column order
/// `[sub, c]` (`sub * H + c`), giving a 0-ULP algebraic identity.
pub(crate) fn permute_adapter_cols_fp16(
    src_fp16: &[u8],
    out_h: usize,
    in_dim: usize,
    hidden: usize,
) -> Result<Vec<u8>> {
    if hidden == 0 || !in_dim.is_multiple_of(hidden) {
        bail!("vision_adapter.fc1 in_dim={in_dim} not divisible by hidden={hidden}");
    }
    let m2 = in_dim / hidden;
    let expected = out_h
        .checked_mul(in_dim)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("vision_adapter.fc1 byte size overflow"))?;
    if src_fp16.len() != expected {
        bail!(
            "vision_adapter.fc1 FP16 len {} != expected {expected}",
            src_fp16.len()
        );
    }
    let mut dst = vec![0u8; expected];
    for r in 0..out_h {
        let row_src = &src_fp16[r * in_dim * 2..(r + 1) * in_dim * 2];
        let row_dst = &mut dst[r * in_dim * 2..(r + 1) * in_dim * 2];
        for c in 0..hidden {
            for sub in 0..m2 {
                let s_idx = (c * m2 + sub) * 2;
                let d_idx = (sub * hidden + c) * 2;
                row_dst[d_idx] = row_src[s_idx];
                row_dst[d_idx + 1] = row_src[s_idx + 1];
            }
        }
    }
    Ok(dst)
}

/// Emits all Muse-Glimmer vision weights into Phase 1 (replicated, deduped on ranks 1..TP-1).
pub(super) fn emit_replicated(
    writers: &mut [OnecwWriter],
    src: &dyn WeightSource,
    vm: &MuseGlimmerVisionPackMeta,
) -> Result<usize> {
    let mut emitted = 0usize;

    // 1. Patch embedding (axis-permuted `[O, T, C, P, P] -> [O, C, T, P, P]`) & pos_emb table.
    let pe_meta = src
        .meta(PATCH_EMB_KEY)
        .ok_or_else(|| anyhow::anyhow!("missing '{PATCH_EMB_KEY}'"))?;
    let pe_fp16 = bytes_to_fp16(pe_meta.dtype, &src.read_tensor_vec(PATCH_EMB_KEY)?)?;
    let pe_perm = permute_patch_embed_tc_to_ct_fp16(
        &pe_fp16,
        vm.hidden_size,
        vm.temporal_patch_size,
        vm.patch_size * vm.patch_size,
    )?;
    emit_rep_raw_all(
        writers,
        "vision.patch_embedding.weight",
        &pe_perm,
        "fp16",
        "row_major",
        vec![pe_meta.shape[0] as i64, pe_meta.shape[1] as i64],
        1.0,
    )?;
    emitted += 1;

    emit_rep_fp16_all(
        writers,
        src,
        POS_EMB_KEY,
        "vision.position_embedding_table.weight",
    )?;
    emitted += 1;

    for (src_k, dst_k) in [
        ("model.vision_tower.ln_pre.weight", "vision.ln_pre.weight"),
        ("model.vision_tower.ln_pre.bias", "vision.ln_pre.bias"),
        ("model.vision_tower.ln_post.weight", "vision.ln_post.weight"),
        ("model.vision_tower.ln_post.bias", "vision.ln_post.bias"),
    ] {
        emit_rep_fp16_all(writers, src, src_k, dst_k)?;
        emitted += 1;
    }

    // 2. ViT layers: dequantize MXFP8/NVFP4/dense to FP16 in bounded parallel batches for fast
    //    packing while keeping peak RAM low (~450 MiB for 6 layers in flight).
    const LAYER_BATCH: usize = 6;
    for batch_start in (0..vm.num_hidden_layers).step_by(LAYER_BATCH) {
        let batch_end = (batch_start + LAYER_BATCH).min(vm.num_hidden_layers);
        let prepared: Vec<PreparedVisionLayer> = std::thread::scope(|scope| {
            let handles: Vec<_> = (batch_start..batch_end)
                .map(|l| scope.spawn(move || prepare_vision_layer(src, l, vm)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_| {
                        anyhow::anyhow!("Muse-Glimmer vision packer thread panicked")
                    })?
                })
                .collect::<Result<Vec<_>>>()
        })?;

        for layer in prepared {
            for t in layer.tensors {
                emit_rep_raw_all(writers, &t.name, &t.data, "fp16", "row_major", t.shape, 1.0)?;
                emitted += 1;
            }
        }
    }

    // 3. Vision adapter (`fc1` column-permuted `[c, sub] -> [sub, c]`, `fc2`) & `vision_projection`.
    let (ad1_fp16, ad1_shape) = load_vision_linear_fp16(src, "model.vision_adapter.fc1")?;
    let ad1_perm = permute_adapter_cols_fp16(
        &ad1_fp16,
        ad1_shape[0] as usize,
        ad1_shape[1] as usize,
        vm.hidden_size,
    )?;
    emit_rep_raw_all(
        writers,
        "vision.adapter.fc1.weight",
        &ad1_perm,
        "fp16",
        "row_major",
        ad1_shape,
        1.0,
    )?;
    emitted += 1;

    let (ad2_fp16, ad2_shape) = load_vision_linear_fp16(src, "model.vision_adapter.fc2")?;
    emit_rep_raw_all(
        writers,
        "vision.adapter.fc2.weight",
        &ad2_fp16,
        "fp16",
        "row_major",
        ad2_shape,
        1.0,
    )?;
    emitted += 1;

    let (proj_fp16, proj_shape) = load_vision_linear_fp16(src, "model.vision_projection")?;
    emit_rep_raw_all(
        writers,
        "vision.projection.weight",
        &proj_fp16,
        "fp16",
        "row_major",
        proj_shape,
        1.0,
    )?;
    emitted += 1;

    Ok(emitted)
}

struct PreparedTensor {
    name: String,
    shape: Vec<i64>,
    data: Vec<u8>,
}

struct PreparedVisionLayer {
    tensors: Vec<PreparedTensor>,
}

fn prepare_vision_layer(
    src: &dyn WeightSource,
    l: usize,
    vm: &MuseGlimmerVisionPackMeta,
) -> Result<PreparedVisionLayer> {
    let sp = format!("model.vision_tower.layers.{l}");
    let dp = format!("vision.layers.{l}");
    let mut tensors = Vec::with_capacity(12);

    for suf in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"] {
        let sk = format!("{sp}.{suf}");
        let meta = src
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
        let fp16 = bytes_to_fp16(meta.dtype, &src.read_tensor_vec(&sk)?)?;
        tensors.push(PreparedTensor {
            name: format!("{dp}.{suf}"),
            shape: meta.shape.iter().map(|&d| d as i64).collect(),
            data: fp16,
        });
    }

    // Fuse `q_proj`, `k_proj`, `v_proj` -> `[3*H, H]` FP16 + `[3*H]` bias.
    let (wq, sq) = load_vision_linear_fp16(src, &format!("{sp}.attn.q_proj"))?;
    let (wk, sk) = load_vision_linear_fp16(src, &format!("{sp}.attn.k_proj"))?;
    let (wv, sv) = load_vision_linear_fp16(src, &format!("{sp}.attn.v_proj"))?;
    if sq != sk || sq != sv || sq[0] as usize != vm.hidden_size || sq[1] as usize != vm.hidden_size
    {
        bail!(
            "vision layer {l} q/k/v shapes {:?}/{:?}/{:?} != [{}, {}]",
            sq,
            sk,
            sv,
            vm.hidden_size,
            vm.hidden_size
        );
    }
    let mut qkv = Vec::with_capacity(wq.len() + wk.len() + wv.len());
    qkv.extend_from_slice(&wq);
    qkv.extend_from_slice(&wk);
    qkv.extend_from_slice(&wv);
    tensors.push(PreparedTensor {
        name: format!("{dp}.attn.qkv.weight"),
        shape: vec![3 * sq[0], sq[1]],
        data: qkv,
    });
    if let (Some(bq), Some(bk), Some(bv)) = (
        load_opt_bias_fp16(src, &format!("{sp}.attn.q_proj.bias"))?,
        load_opt_bias_fp16(src, &format!("{sp}.attn.k_proj.bias"))?,
        load_opt_bias_fp16(src, &format!("{sp}.attn.v_proj.bias"))?,
    ) {
        let mut qkv_b = Vec::with_capacity(bq.len() + bk.len() + bv.len());
        qkv_b.extend_from_slice(&bq);
        qkv_b.extend_from_slice(&bk);
        qkv_b.extend_from_slice(&bv);
        tensors.push(PreparedTensor {
            name: format!("{dp}.attn.qkv.bias"),
            shape: vec![3 * sq[0]],
            data: qkv_b,
        });
    }

    for (src_suf, dst_suf) in [
        ("attn.proj", "attn.proj"),
        ("mlp.fc1", "mlp.fc1"),
        ("mlp.fc2", "mlp.fc2"),
    ] {
        let (w, s) = load_vision_linear_fp16(src, &format!("{sp}.{src_suf}"))?;
        tensors.push(PreparedTensor {
            name: format!("{dp}.{dst_suf}.weight"),
            shape: s.clone(),
            data: w,
        });
        if let Some(b) = load_opt_bias_fp16(src, &format!("{sp}.{src_suf}.bias"))? {
            tensors.push(PreparedTensor {
                name: format!("{dp}.{dst_suf}.bias"),
                shape: vec![s[0]],
                data: b,
            });
        }
    }

    Ok(PreparedVisionLayer { tensors })
}

fn load_opt_bias_fp16(src: &dyn WeightSource, key: &str) -> Result<Option<Vec<u8>>> {
    let Some(meta) = src.meta(key) else {
        return Ok(None);
    };
    Ok(Some(bytes_to_fp16(meta.dtype, &src.read_tensor_vec(key)?)?))
}

/// Loads a Muse-Glimmer vision linear matrix (MXFP8, NVFP4, or BF16/FP16/F32 dense) as FP16 `[N, K]`.
fn load_vision_linear_fp16(src: &dyn WeightSource, hf_prefix: &str) -> Result<(Vec<u8>, Vec<i64>)> {
    let w_key = format!("{hf_prefix}.weight");
    let si_key = format!("{hf_prefix}.weight_scale_inv");
    if let (Some(w_meta), Some(s_meta)) = (src.meta(&w_key), src.meta(&si_key))
        && matches!(w_meta.dtype, SourceDtype::Fp8E4m3 | SourceDtype::U8)
        && matches!(s_meta.dtype, SourceDtype::U8 | SourceDtype::Fp8E8m0)
    {
        if w_meta.shape.len() != 2 || s_meta.shape.len() != 2 {
            bail!(
                "expected 2D MXFP8 weight/scale_inv for '{hf_prefix}', got {:?}/{:?}",
                w_meta.shape,
                s_meta.shape
            );
        }
        let (n, k) = (w_meta.shape[0], w_meta.shape[1]);
        let codes = src.read_tensor_vec(&w_key)?;
        let scales = src.read_tensor_vec(&si_key)?;
        let fp16 = dequant_mxfp8_to_fp16(&codes, &scales, n, k)?;
        return Ok((fp16, vec![n as i64, k as i64]));
    }

    match detect_linear_fmt(src, hf_prefix)? {
        fmt @ (LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt) => {
            let k_info = resolve_nvfp4_keys(src, hf_prefix, fmt)?;
            let c_meta = src
                .meta(&k_info.codes_key)
                .ok_or_else(|| anyhow::anyhow!("missing '{}'", k_info.codes_key))?;
            if c_meta.shape.len() != 2 {
                bail!(
                    "expected 2D NVFP4 '{}', got {:?}",
                    k_info.codes_key,
                    c_meta.shape
                );
            }
            let (n, k_full) = (c_meta.shape[0], c_meta.shape[1] * 2);
            let codes = src.read_tensor_vec(&k_info.codes_key)?;
            let scales = src.read_tensor_vec(&k_info.scales_key)?;
            let fp16 = dequant_nvfp4_to_fp16(&codes, &scales, n, k_full, k_info.eff_scale)?;
            Ok((fp16, vec![n as i64, k_full as i64]))
        }
        LinearFmt::Dense => {
            let meta = src
                .meta(&w_key)
                .ok_or_else(|| anyhow::anyhow!("missing '{w_key}'"))?;
            let fp16 = bytes_to_fp16(meta.dtype, &src.read_tensor_vec(&w_key)?)?;
            let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
            Ok((fp16, shape))
        }
        other => bail!("unsupported Muse-Glimmer vision linear format {other:?} for '{hf_prefix}'"),
    }
}

fn read_max_image_tokens(model_dir: &Path, vc: Option<&Value>) -> Option<usize> {
    if let Ok(raw) = fs::read_to_string(model_dir.join("processor_config.json"))
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
        && let Some(mt) = val
            .get("image_processor")
            .and_then(|ip| ip.get("max_image_tokens"))
            .or_else(|| val.get("max_image_tokens"))
            .and_then(Value::as_u64)
        && mt > 0
    {
        return Some(mt as usize);
    }
    vc.and_then(|v| v.get("max_image_tokens"))
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
        .map(|v| v as usize)
}

fn isqrt_exact(n: usize) -> Option<usize> {
    let s = (n as f64).sqrt().round() as usize;
    (s.checked_mul(s) == Some(n)).then_some(s)
}
