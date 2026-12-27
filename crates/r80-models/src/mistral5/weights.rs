// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) GPU weight loader, projection fusion & QPN prepacking.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::sync::OnceLock;

use anyhow::{Result, bail};
use r80_ops::mem as ops_mem;
use r80_ops::moe as ops_moe;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatMoeMxfp4PrepackDesc,
    OnecatMoeNvfp4PrepackDesc, OnecatQuantLayout, OnecatStream, Session, Sm8Matrix,
};
use r80_plan::{ModelConfig, SM70ExecutionPlan, SpecAccelPolicy};
use r80_weights::{LoadedTensor, WeightArena};
use tracing::info;

use crate::LinearWeight;
use crate::blocks::DraftList;

use super::m8_pack::pack_mistral5_static_m8;
use super::pp_io::load_stage_io_weights;
use super::types::{
    DsaSm8Weights, GdpSm8Weights, Mistral5BlockSpec, Mistral5BlockWeights, Mistral5DenseFfnWeights,
    Mistral5DsaIndexerWeights, Mistral5DsaWeights, Mistral5FfnWeights, Mistral5FitqExperts,
    Mistral5GdpWeights, Mistral5LatentMoEWeights, Mistral5MixerWeights, Mistral5MtpWeights,
    Mistral5Weights, WideResLogits,
};
use super::zero_copy::{
    resolve_dsa_arena_views, resolve_gdp_arena_views, should_use_zero_copy_proj,
};

const MXFP4_PREPACK_WS_MIN_BYTES: usize = 64 * 1024 * 1024;

/// Single reusable temporary GPU scratch buffer for load-time MXFP4/NVFP4 QPN prepacking;
/// synced and dropped before returning from `load_mistral5_weights` (zero permanent VRAM cost).
struct PrepackScratch {
    buf: Option<DeviceBuffer>,
}

impl PrepackScratch {
    fn ensure(
        &mut self,
        sess: &Session,
        min_bytes: usize,
        stream: OnecatStream,
    ) -> Result<&DeviceBuffer> {
        if self.buf.as_ref().is_none_or(|b| b.len() < min_bytes) {
            if self.buf.is_some() {
                ops_mem::stream_sync(stream)?;
            }
            self.buf = Some(sess.alloc_buffer(min_bytes)?);
        }
        self.buf
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Mistral5 QPN prepack workspace unavailable"))
    }
}

fn req_ptr<'a>(arena: &'a WeightArena, key: &str) -> Result<(&'a LoadedTensor, DevicePtr)> {
    let (meta, raw) = arena.get(key)?;
    Ok((meta, DevicePtr::from_raw(raw)))
}

fn opt_ptr(arena: &WeightArena, key: &str) -> DevicePtr {
    arena
        .get_opt(key)
        .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p))
}

fn req_first_ptr<'a>(
    arena: &'a WeightArena,
    keys: &[&str],
    label: &str,
) -> Result<(&'a LoadedTensor, DevicePtr)> {
    for &key in keys {
        if let Some((m, p)) = arena.get_opt(key) {
            return Ok((m, DevicePtr::from_raw(p)));
        }
    }
    bail!("Mistral5 missing {label}: tried {keys:?}")
}

fn req_fp32_ptr(arena: &WeightArena, key: &str) -> Result<DevicePtr> {
    let (meta, ptr) = req_ptr(arena, key)?;
    if meta.dtype != OnecatDtype::ONECAT_DTYPE_FP32 {
        bail!("Mistral5 '{key}' expected FP32, got {:?}", meta.dtype);
    }
    Ok(ptr)
}

fn opt_fp32_ptr(arena: &WeightArena, key: &str) -> Result<DevicePtr> {
    if arena.has(key) {
        req_fp32_ptr(arena, key)
    } else {
        Ok(DevicePtr::null())
    }
}

fn fp16_rows_cols(meta: &LoadedTensor, key: &str) -> Result<(usize, usize)> {
    if meta.dtype != OnecatDtype::ONECAT_DTYPE_FP16 {
        bail!(
            "Mistral5 '{key}' expected FP16 for concat, got {:?}",
            meta.dtype
        );
    }
    match meta.shape.as_slice() {
        [r, c] | [r, 1, c] if *r > 0 && *c > 0 => Ok((*r as usize, *c as usize)),
        other => bail!("Mistral5 '{key}' expected 2D/[R,1,C] shape, got {other:?}"),
    }
}

/// Concatenates FP16 matrices `[R_i, C]` along the row dimension on GPU once at load,
/// optionally zero-padding total rows up to a multiple of `pad_rows_to` (>= 1) so downstream
/// Volta HMMA884 decode kernels satisfy `(N & 31) == 0`.
fn gpu_concat_fp16_rows_padded(
    sess: &Session,
    arena: &WeightArena,
    keys: &[String],
    pad_rows_to: usize,
    label: &str,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let mut parts = Vec::with_capacity(keys.len());
    let mut expected_cols: Option<usize> = None;
    let mut total_rows = 0usize;
    let mut total_bytes = 0usize;
    for key in keys {
        let (meta, ptr) = req_ptr(arena, key)?;
        let (rows, cols) = fp16_rows_cols(meta, key)?;
        if let Some(ec) = expected_cols
            && cols != ec
        {
            bail!("Mistral5 {label}: '{key}' cols={cols} != expected {ec}");
        }
        expected_cols = Some(cols);
        let nbytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("Mistral5 {label}: byte overflow for '{key}'"))?;
        if (meta.nbytes as usize) < nbytes {
            bail!(
                "Mistral5 {label}: '{key}' nbytes={} < {nbytes}",
                meta.nbytes
            );
        }
        parts.push((ptr, nbytes));
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| anyhow::anyhow!("Mistral5 {label}: row overflow"))?;
        total_bytes = total_bytes
            .checked_add(nbytes)
            .ok_or_else(|| anyhow::anyhow!("Mistral5 {label}: total byte overflow"))?;
    }
    let cols = expected_cols.unwrap_or(0);
    let align = pad_rows_to.max(1);
    let padded_rows = total_rows.next_multiple_of(align);
    let alloc_bytes = padded_rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("Mistral5 {label}: padded byte overflow"))?;
    let dst = if alloc_bytes > total_bytes {
        sess.alloc_zeroed(alloc_bytes, stream)?
    } else {
        sess.alloc_buffer(total_bytes)?
    };
    let mut off = 0usize;
    for (src, nbytes) in parts {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&dst, off),
            src,
            nbytes,
            stream,
        )?;
        off += nbytes;
    }
    Ok(dst)
}

/// Concatenates FP16 matrices `[R_i, C]` along the row dimension on GPU once at load.
fn gpu_concat_fp16_rows(
    sess: &Session,
    arena: &WeightArena,
    keys: &[String],
    label: &str,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    gpu_concat_fp16_rows_padded(sess, arena, keys, 1, label, stream)
}

fn load_wide_res_logits(
    arena: &WeightArena,
    prefix: &str,
    conn: &str,
    wide_streams: usize,
    read_fallback: Option<&str>,
) -> Result<WideResLogits> {
    let read_k = format!("{prefix}.{conn}.reader.read_logit");
    let write_k = format!("{prefix}.{conn}.writer.write_logit");
    let ret_k = format!("{prefix}.{conn}.writer.discount.retention_logit");
    if wide_streams <= 1 && !arena.has(&write_k) && !arena.has(&ret_k) {
        return Ok(WideResLogits {
            read: DevicePtr::null(),
            write: DevicePtr::null(),
            retention: DevicePtr::null(),
        });
    }
    let read = if arena.has(&read_k) {
        req_fp32_ptr(arena, &read_k)?
    } else if let Some(fb) = read_fallback
        && arena.has(fb)
    {
        req_fp32_ptr(arena, fb)?
    } else {
        req_fp32_ptr(arena, &read_k)?
    };
    Ok(WideResLogits {
        read,
        write: req_fp32_ptr(arena, &write_k)?,
        retention: req_fp32_ptr(arena, &ret_k)?,
    })
}

fn load_gdp_conv1d(
    sess: &Session,
    arena: &WeightArena,
    ap: &str,
    stream: OnecatStream,
) -> Result<(DeviceBuffer, DevicePtr)> {
    let w_keys = [
        format!("{ap}.q_conv1d.weight"),
        format!("{ap}.k_conv1d.weight"),
        format!("{ap}.v_conv1d.weight"),
    ];
    let b_keys = [
        format!("{ap}.q_conv1d.bias"),
        format!("{ap}.k_conv1d.bias"),
        format!("{ap}.v_conv1d.bias"),
    ];
    if !b_keys.iter().any(|k| arena.has(k)) {
        let w = gpu_concat_fp16_rows(sess, arena, &w_keys, "GDP conv1d_weight", stream)?;
        return Ok((w, DevicePtr::null()));
    }
    let mut parts = Vec::with_capacity(3);
    let mut kcols: Option<usize> = None;
    let (mut w_total, mut conv_dim) = (0usize, 0usize);
    for key in &w_keys {
        let (meta, ptr) = req_ptr(arena, key)?;
        let (rows, cols) = fp16_rows_cols(meta, key)?;
        if let Some(kc) = kcols
            && cols != kc
        {
            bail!("Mistral5 GDP conv1d '{key}' kernel={cols} != expected {kc}");
        }
        kcols = Some(cols);
        let nbytes = rows * cols * 2;
        parts.push((ptr, nbytes, rows));
        w_total += nbytes;
        conv_dim += rows;
    }
    // Pack optional fused FP16 bias in a 256B-aligned tail owned by `conv1d_weight`.
    let bias_off = w_total.next_multiple_of(256);
    let buf = sess.alloc_zeroed(bias_off + conv_dim * 2, stream)?;
    let (mut w_off, mut ch_off) = (0usize, 0usize);
    for (idx, (w_ptr, w_bytes, rows)) in parts.into_iter().enumerate() {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&buf, w_off),
            w_ptr,
            w_bytes,
            stream,
        )?;
        w_off += w_bytes;
        if let Some((bm, raw_b)) = arena.get_opt(&b_keys[idx]) {
            if bm.dtype != OnecatDtype::ONECAT_DTYPE_FP16 || (bm.nbytes as usize) < rows * 2 {
                bail!("Mistral5 invalid GDP conv1d bias '{}'", b_keys[idx]);
            }
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&buf, bias_off + ch_off * 2),
                DevicePtr::from_raw(raw_b),
                rows * 2,
                stream,
            )?;
        }
        ch_off += rows;
    }
    let bias_ptr = DevicePtr::from_buf_offset(&buf, bias_off);
    Ok((buf, bias_ptr))
}

fn req_sm8(arena: &WeightArena, prefix: &str) -> Result<Sm8Matrix> {
    match LinearWeight::resolve(arena, prefix)? {
        LinearWeight::Sm8(m) => Ok(m),
        other => bail!("Mistral5 '{prefix}' expected SM8-G128 weight, got {other:?}"),
    }
}

fn load_gdp_weights(
    sess: &Session,
    arena: &WeightArena,
    mp: &str,
    zero_copy_proj: bool,
    stream: OnecatStream,
) -> Result<Mistral5GdpWeights> {
    let ap = format!("{mp}.attention");
    let (wqkv_gate, zero_copy, sm8_in) = if arena.has(&format!("{ap}.wq.qweight")) {
        let sm8 = GdpSm8Weights {
            wq: req_sm8(arena, &format!("{ap}.wq"))?,
            wk: req_sm8(arena, &format!("{ap}.wk"))?,
            wv: req_sm8(arena, &format!("{ap}.wv"))?,
            wo_gate: req_sm8(arena, &format!("{ap}.wo_gate"))?,
            w_decay: req_sm8(arena, &format!("{ap}.w_decay"))?,
            w_beta: req_sm8(arena, &format!("{ap}.w_beta"))?,
        };
        (None, None, Some(sm8))
    } else if zero_copy_proj {
        (None, Some(resolve_gdp_arena_views(arena, &ap)?), None)
    } else {
        let keys: Vec<String> = ["wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"]
            .into_iter()
            .map(|s| format!("{ap}.{s}.weight"))
            .collect();
        let buf = gpu_concat_fp16_rows_padded(sess, arena, &keys, 32, "GDP wqkv_gate_db", stream)?;
        (Some(buf), None, None)
    };
    let (conv1d_weight, conv1d_bias) = load_gdp_conv1d(sess, arena, &ap, stream)?;
    Ok(Mistral5GdpWeights {
        wqkv_gate,
        zero_copy,
        sm8_in,
        wqkv_gate_m8: None,
        conv1d_weight,
        conv1d_bias,
        a_log: req_fp32_ptr(arena, &format!("{ap}.decay.A_log"))?,
        dt_bias: opt_fp32_ptr(arena, &format!("{ap}.decay.dt_bias"))?,
        o_norm: req_ptr(arena, &format!("{ap}.o_norm.weight"))?.1,
        o_proj: LinearWeight::resolve(arena, &format!("{ap}.wo"))?,
        o_proj_m8: None,
    })
}

fn load_dsa_weights(
    sess: &Session,
    arena: &WeightArena,
    ap: &str,
    zero_copy_proj: bool,
    stream: OnecatStream,
) -> Result<Mistral5DsaWeights> {
    let ip = format!("{ap}.indexer");
    let (wqkv, wk_weights_proj, zero_copy, sm8_in) = if arena.has(&format!("{ap}.wq.qweight")) {
        let sm8 = DsaSm8Weights {
            wq: req_sm8(arena, &format!("{ap}.wq"))?,
            wk: req_sm8(arena, &format!("{ap}.wk"))?,
            wv: req_sm8(arena, &format!("{ap}.wv"))?,
            idx_wk: req_sm8(arena, &format!("{ip}.wk"))?,
            idx_wproj: req_sm8(arena, &format!("{ip}.weights_proj"))?,
        };
        (None, None, None, Some(sm8))
    } else if zero_copy_proj {
        (None, None, Some(resolve_dsa_arena_views(arena, ap)?), None)
    } else {
        let qkv_keys = ["wq", "wk", "wv"].map(|s| format!("{ap}.{s}.weight"));
        let kw_keys = ["wk", "weights_proj"].map(|s| format!("{ip}.{s}.weight"));
        let qkv = gpu_concat_fp16_rows(sess, arena, &qkv_keys, "DSA wqkv", stream)?;
        let kw = gpu_concat_fp16_rows(sess, arena, &kw_keys, "DSA idx kw", stream)?;
        (Some(qkv), Some(kw), None, None)
    };
    Ok(Mistral5DsaWeights {
        wqkv,
        zero_copy,
        sm8_in,
        wqkv_idx_m8: None,
        o_proj: LinearWeight::resolve(arena, &format!("{ap}.wo"))?,
        o_proj_m8: None,
        indexer: Mistral5DsaIndexerWeights {
            q_input_norm_w: req_ptr(arena, &format!("{ip}.q_input_norm.weight"))?.1,
            q_input_norm_b: opt_ptr(arena, &format!("{ip}.q_input_norm.bias")),
            wq_b: LinearWeight::resolve(arena, &format!("{ip}.wq_b"))?,
            wq_b_m8: None,
            wk_weights_proj,
            k_norm_w: req_ptr(arena, &format!("{ip}.k_norm.weight"))?.1,
            k_norm_b: opt_ptr(arena, &format!("{ip}.k_norm.bias")),
        },
    })
}

fn prepack_mxfp4_in_place(
    sess: &Session,
    codes: DevicePtr,
    scales: DevicePtr,
    dims: (i32, i32, i32),
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let (num_experts, n_rows, k_cols) = dims;
    let gbytes = (num_experts as usize) * 4;
    let gscales_buf = sess.alloc_zeroed(gbytes, stream)?;
    let min_ws = ((n_rows as usize) * (k_cols as usize))
        .div_ceil(2)
        .next_multiple_of(256)
        + ((n_rows as usize) * (k_cols as usize))
            .div_ceil(32)
            .next_multiple_of(256)
        + gbytes.next_multiple_of(256);
    let ws = scratch.ensure(sess, min_ws.max(MXFP4_PREPACK_WS_MIN_BYTES), stream)?;
    ops_moe::moe_mxfp4_qpn_prepack(
        sess,
        &OnecatMoeMxfp4PrepackDesc {
            codes_inout: DeviceMutPtr::from_raw_u64(codes.as_u64()).as_mut_ptr(),
            scales_inout: DeviceMutPtr::from_raw_u64(scales.as_u64()).as_mut_ptr(),
            gscales_out: DeviceMutPtr::from_buf(&gscales_buf).as_typed_mut_ptr::<f32>(),
            workspace: ws.as_mut_ptr(),
            workspace_bytes: ws.len(),
            num_experts,
            n_rows,
            k_cols,
        },
        stream,
    )?;
    Ok(gscales_buf)
}

fn prepack_nvfp4_in_place(
    sess: &Session,
    codes: DevicePtr,
    scales: DevicePtr,
    bytes: (usize, usize),
    dims: (i32, i32, i32),
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<()> {
    let ((code_bytes, scale_bytes), (num_experts, n_rows, k_cols)) = (bytes, dims);
    let scale_off = code_bytes.next_multiple_of(256);
    let need_ws = scale_off
        .checked_add(scale_bytes)
        .ok_or_else(|| anyhow::anyhow!("Mistral5 NVFP4 prepack workspace overflow"))?;
    let ws = scratch.ensure(sess, need_ws, stream)?;
    ops_moe::moe_nvfp4_qpn_prepack(
        &OnecatMoeNvfp4PrepackDesc {
            raw_codes: codes.as_ptr(),
            raw_scales: scales.as_ptr(),
            dst_qcodes: ws.as_mut_ptr(),
            dst_qscales: DeviceMutPtr::from_buf_offset(ws, scale_off).as_mut_ptr(),
            num_experts,
            n_rows,
            k_cols,
            vec4_interleaved: false,
            is_w13: false,
        },
        stream,
    )?;
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_raw_u64(codes.as_u64()),
        DevicePtr::from_buf(ws),
        code_bytes,
        stream,
    )?;
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_raw_u64(scales.as_u64()),
        DevicePtr::from_buf_offset(ws, scale_off),
        scale_bytes,
        stream,
    )
}

/// Norm of a MoE's shortcut input, or `None` when its experts read the post-attention state.
/// Every trunk block has a shortcut; the draft layer only if its checkpoint holds the norm.
pub(super) fn shortcut_norm_key(
    has: impl Fn(&str) -> bool,
    prefix: &str,
    is_mtp: bool,
) -> Option<String> {
    let own = format!("{prefix}.shortcut_moe_pre_norm.weight");
    if has(&own) {
        return Some(own);
    }
    (!is_mtp).then(|| format!("{prefix}.ffn_norm.weight"))
}

fn load_latent_moe_weights(
    sess: &Session,
    arena: &WeightArena,
    prefix: &str,
    is_mtp: bool,
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<Mistral5LatentMoEWeights> {
    let shortcut_read_logit = if is_mtp {
        DevicePtr::null()
    } else {
        opt_fp32_ptr(arena, &format!("{prefix}.shortcut_moe_reader.read_logit"))?
    };
    let shortcut_norm = match shortcut_norm_key(|k| arena.has(k), prefix, is_mtp) {
        Some(key) => req_ptr(arena, &key)?.1,
        None => DevicePtr::null(),
    };
    let (gate_weight, gate_sm8) = match LinearWeight::resolve(arena, &format!("{prefix}.gate"))? {
        LinearWeight::Fp16 { weight, .. } => (weight, None),
        LinearWeight::Sm8(m) => (DevicePtr::null(), Some(m)),
        other => bail!("Mistral5 '{prefix}.gate' unsupported weight type {other:?}"),
    };

    let fitq_prefix = format!("{prefix}.experts.fitq_relu2");
    let fitq_meta_key = format!("{fitq_prefix}.meta");
    if arena.has(&fitq_meta_key) {
        let (meta_t, meta_p) = req_ptr(arena, &fitq_meta_key)?;
        if (meta_t.nbytes as usize) < 16 * 4 {
            bail!("Mistral5 '{fitq_meta_key}' nbytes={} < 64", meta_t.nbytes);
        }
        let mut meta = [0i32; 16];
        ops_mem::memcpy_d2h_slice_async(&mut meta, meta_p, stream)?;
        ops_mem::stream_sync(stream)?;
        let (version, num_experts, hidden_size, max_inter, w1_code, w2_code) =
            (meta[0], meta[1], meta[2], meta[3], meta[4], meta[5]);
        if version != 1 {
            bail!("Mistral5 '{fitq_meta_key}' unsupported version {version} (expected 1)");
        }
        if meta[6..10] != [128, 64, 64, 128] {
            bail!(
                "Mistral5 '{fitq_meta_key}' unsupported rotations {:?} (expected [128, 64, 64, 128])",
                &meta[6..10]
            );
        }
        let clamp_limit = f32::from_bits(meta[10] as u32);
        let (_, pool) = req_ptr(arena, &format!("{fitq_prefix}.pool"))?;
        let (ex_t, experts) = req_ptr(arena, &format!("{fitq_prefix}.experts"))?;
        let need_ex_bytes = (num_experts.max(0) as usize).saturating_mul(64);
        if (ex_t.nbytes as usize) < need_ex_bytes {
            bail!(
                "Mistral5 '{fitq_prefix}.experts' nbytes={} < {need_ex_bytes}",
                ex_t.nbytes
            );
        }
        let (_, w1_in_signs) = req_ptr(arena, &format!("{fitq_prefix}.w1_in_signs"))?;
        return Ok(Mistral5LatentMoEWeights {
            shortcut_read_logit,
            shortcut_norm,
            gate_weight,
            gate_sm8,
            gate_m8: None,
            router_biases: opt_fp32_ptr(arena, &format!("{prefix}.router_biases"))?,
            down_proj: LinearWeight::resolve(arena, &format!("{prefix}.routed_expert_down_proj"))?,
            down_rep_cache: OnceLock::new(),
            routed_norm: req_ptr(arena, &format!("{prefix}.routed_expert_norm.weight"))?.1,
            up_proj: LinearWeight::resolve(arena, &format!("{prefix}.routed_expert_up_proj"))?,
            up_proj_m8: None,
            shared_w1: LinearWeight::resolve(arena, &format!("{prefix}.shared_experts.w1"))?,
            shared_w1_m8: None,
            shared_w2: LinearWeight::resolve(arena, &format!("{prefix}.shared_experts.w2"))?,
            shared_w2_m8: None,
            shared_up_m8: None,
            w1_qcodes: DevicePtr::null(),
            w1_qscales: DevicePtr::null(),
            w1_gscales: DevicePtr::null(),
            w2_qcodes: DevicePtr::null(),
            w2_qscales: DevicePtr::null(),
            w2_gscales: DevicePtr::null(),
            fitq: Some(Mistral5FitqExperts {
                pool,
                experts,
                w1_in_signs,
                num_experts,
                hidden_size,
                max_inter,
                w1_code,
                w2_code,
                clamp_limit,
            }),
            inter_local: max_inter,
            scale_mode: 2,
            _owned_bufs: Vec::new(),
        });
    }

    let (w1_m, w1_p) = req_ptr(arena, &format!("{prefix}.experts.w1.weight"))?;
    let (s1_m, s1_p) = req_ptr(arena, &format!("{prefix}.experts.w1.weight_scale"))?;
    let (w2_m, w2_p) = req_ptr(arena, &format!("{prefix}.experts.w2.weight"))?;
    let (s2_m, s2_p) = req_ptr(arena, &format!("{prefix}.experts.w2.weight_scale"))?;
    if w1_m.shape.len() != 3 || w2_m.shape.len() != 3 {
        bail!(
            "Mistral5 '{prefix}' routed experts expected 3D shapes, got w1={:?} w2={:?}",
            w1_m.shape,
            w2_m.shape
        );
    }
    let (e_cnt, inter_loc, latent) = (
        w1_m.shape[0] as i32,
        w1_m.shape[1] as i32,
        (w1_m.shape[2] * 2) as i32,
    );
    if e_cnt <= 0
        || inter_loc <= 0
        || latent <= 0
        || w2_m.shape[0] as i32 != e_cnt
        || w2_m.shape[1] as i32 != latent
        || (w2_m.shape[2] * 2) as i32 != inter_loc
    {
        bail!(
            "Mistral5 '{prefix}' expert shape mismatch: w1={:?} w2={:?}",
            w1_m.shape,
            w2_m.shape
        );
    }

    let gs1_k = format!("{prefix}.experts.w1.weight_scale_2");
    let gs2_k = format!("{prefix}.experts.w2.weight_scale_2");
    let is_nvfp4 = w1_m.dtype == OnecatDtype::ONECAT_DTYPE_NVFP4_E2M1
        || s1_m.dtype == OnecatDtype::ONECAT_DTYPE_FP8_E4M3
        || arena.has(&gs1_k);

    let (w1_gscales, w2_gscales, scale_mode, owned_bufs) = if !is_nvfp4 {
        let (g1_b, g2_b) = (
            prepack_mxfp4_in_place(
                sess,
                w1_p,
                s1_p,
                (e_cnt, inter_loc, latent),
                scratch,
                stream,
            )?,
            prepack_mxfp4_in_place(
                sess,
                w2_p,
                s2_p,
                (e_cnt, latent, inter_loc),
                scratch,
                stream,
            )?,
        );
        let (g1, g2) = (DevicePtr::from_buf(&g1_b), DevicePtr::from_buf(&g2_b));
        (g1, g2, 0i32, vec![g1_b, g2_b])
    } else {
        if w1_m.layout != OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 {
            let b1 = (w1_m.nbytes as usize, s1_m.nbytes as usize);
            let b2 = (w2_m.nbytes as usize, s2_m.nbytes as usize);
            for (cp, sp, bytes, dims) in [
                (w1_p, s1_p, b1, (e_cnt, inter_loc, latent)),
                (w2_p, s2_p, b2, (e_cnt, latent, inter_loc)),
            ] {
                prepack_nvfp4_in_place(sess, cp, sp, bytes, dims, scratch, stream)?;
            }
        }
        (
            opt_fp32_ptr(arena, &gs1_k)?,
            opt_fp32_ptr(arena, &gs2_k)?,
            1i32,
            Vec::new(),
        )
    };

    Ok(Mistral5LatentMoEWeights {
        shortcut_read_logit,
        shortcut_norm,
        gate_weight,
        gate_sm8,
        gate_m8: None,
        router_biases: opt_fp32_ptr(arena, &format!("{prefix}.router_biases"))?,
        down_proj: LinearWeight::resolve(arena, &format!("{prefix}.routed_expert_down_proj"))?,
        down_rep_cache: OnceLock::new(),
        routed_norm: req_ptr(arena, &format!("{prefix}.routed_expert_norm.weight"))?.1,
        up_proj: LinearWeight::resolve(arena, &format!("{prefix}.routed_expert_up_proj"))?,
        up_proj_m8: None,
        shared_w1: LinearWeight::resolve(arena, &format!("{prefix}.shared_experts.w1"))?,
        shared_w1_m8: None,
        shared_w2: LinearWeight::resolve(arena, &format!("{prefix}.shared_experts.w2"))?,
        shared_w2_m8: None,
        shared_up_m8: None,
        w1_qcodes: w1_p,
        w1_qscales: s1_p,
        w1_gscales,
        w2_qcodes: w2_p,
        w2_qscales: s2_p,
        w2_gscales,
        fitq: None,
        inter_local: inter_loc,
        scale_mode,
        _owned_bufs: owned_bufs,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mtp_weights(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    is_first_stage: bool,
    is_last_stage: bool,
    zero_copy_proj: bool,
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<Option<Mistral5MtpWeights>> {
    let enabled = is_first_stage
        && is_last_stage
        && plan.mtp_steps > 0
        && plan.accel.spec.policy != SpecAccelPolicy::DFlash2Parallel;
    let has_eh = arena.has("mtp.eh_proj.weight") || arena.has("mtp.eh_proj.qweight");
    let has_wq = arena.has("mtp.layers.0.attention.wq.weight")
        || arena.has("mtp.layers.0.attention.wq.qweight");
    if !enabled || !has_eh || !has_wq {
        return Ok(None);
    }
    Ok(Some(Mistral5MtpWeights {
        norm_e: req_ptr(arena, "mtp.norm_e.weight")?.1,
        norm_h: req_ptr(arena, "mtp.norm_h.weight")?.1,
        norm: req_ptr(arena, "mtp.norm.weight")?.1,
        eh_proj: LinearWeight::resolve(arena, "mtp.eh_proj")?,
        eh_proj_m8: None,
        attn_norm: req_ptr(arena, "mtp.layers.0.attention_norm.weight")?.1,
        dsa: load_dsa_weights(
            sess,
            arena,
            "mtp.layers.0.attention",
            zero_copy_proj,
            stream,
        )?,
        ffn_norm: req_ptr(arena, "mtp.layers.0.ffn_norm.weight")?.1,
        moe: load_latent_moe_weights(sess, arena, "mtp.layers.0", true, scratch, stream)?,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_mistral5_weights(
    sess: &Session,
    arena: WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    blocks: &[Mistral5BlockSpec],
    rank: usize,
    is_first_stage: bool,
    is_last_stage: bool,
    stream: OnecatStream,
) -> Result<Mistral5Weights> {
    let tp_size = plan.tp_size.max(1);
    let wide_streams = model_cfg.wide_residual_streams.max(1);
    let io = load_stage_io_weights(
        sess,
        &arena,
        model_cfg,
        plan,
        rank,
        is_first_stage,
        is_last_stage,
        stream,
    )?;
    let (
        embed,
        wide_readout_logit,
        final_norm,
        lm_head_weight,
        vocab_local,
        vocab_offset,
        lm_head_sharded,
    ) = (
        io.embed,
        io.wide_readout_logit,
        io.final_norm,
        io.lm_head_weight,
        io.vocab_local,
        io.vocab_offset,
        io.lm_head_sharded,
    );

    let has_mtp_arena = is_first_stage
        && is_last_stage
        && plan.mtp_steps > 0
        && (arena.has("mtp.eh_proj.weight") || arena.has("mtp.eh_proj.qweight"));
    let zero_copy_proj = should_use_zero_copy_proj(plan, &arena, model_cfg, blocks, has_mtp_arena);
    let mut scratch = PrepackScratch { buf: None };
    let mut loaded_blocks = Vec::with_capacity(blocks.len());
    let (mut gdp_n, mut dsa_n, mut dense_n, mut moe_n) = (0usize, 0usize, 0usize, 0usize);
    let mut scale_mode = -1i32;

    for &spec in blocks {
        let mp = format!("layers.{}", spec.mixer_sublayer);
        let attn_conn =
            load_wide_res_logits(&arena, &mp, "attention_connection", wide_streams, None)?;
        let (_, attn_norm) = req_ptr(&arena, &format!("{mp}.attention_norm.weight"))?;
        let mixer = if spec.is_gdp {
            gdp_n += 1;
            Mistral5MixerWeights::Gdp(load_gdp_weights(sess, &arena, &mp, zero_copy_proj, stream)?)
        } else {
            dsa_n += 1;
            Mistral5MixerWeights::Dsa(load_dsa_weights(
                sess,
                &arena,
                &format!("{mp}.attention"),
                zero_copy_proj,
                stream,
            )?)
        };

        let (ffn_conn, ffn_norm, ffn) = if let Some(ffn_sl) = spec.ffn_sublayer {
            let fp = format!("layers.{ffn_sl}");
            let sc_fb = format!("{fp}.shortcut_moe_reader.read_logit");
            let conn = load_wide_res_logits(
                &arena,
                &fp,
                "ffn_connection",
                wide_streams,
                spec.is_moe.then_some(sc_fb.as_str()),
            )?;
            if spec.is_moe {
                moe_n += 1;
                let (_, norm) = req_first_ptr(
                    &arena,
                    &[
                        &format!("{fp}.ffn_norm.weight"),
                        &format!("{fp}.shortcut_moe_pre_norm.weight"),
                    ],
                    &format!("{fp} ffn_norm"),
                )?;
                let moe = load_latent_moe_weights(sess, &arena, &fp, false, &mut scratch, stream)?;
                scale_mode = moe.scale_mode;
                (
                    Some(conn),
                    norm,
                    Mistral5FfnWeights::LatentMoE(Box::new(moe)),
                )
            } else {
                dense_n += 1;
                let (_, norm) = req_ptr(&arena, &format!("{fp}.ffn_norm.weight"))?;
                let w1 = LinearWeight::resolve(&arena, &format!("{fp}.ffn.ffn.w1"))
                    .or_else(|_| LinearWeight::resolve(&arena, &format!("{fp}.ffn.w1")))?;
                let w2 = LinearWeight::resolve(&arena, &format!("{fp}.ffn.ffn.w2"))
                    .or_else(|_| LinearWeight::resolve(&arena, &format!("{fp}.ffn.w2")))?;
                (
                    Some(conn),
                    norm,
                    Mistral5FfnWeights::Dense(Mistral5DenseFfnWeights {
                        w1,
                        w1_m8: None,
                        w2,
                        w2_m8: None,
                    }),
                )
            }
        } else {
            (None, DevicePtr::null(), Mistral5FfnWeights::None)
        };

        loaded_blocks.push(Mistral5BlockWeights {
            spec,
            attn_conn,
            attn_norm,
            mixer,
            ffn_conn,
            ffn_norm,
            ffn,
        });
    }

    let mtp = load_mtp_weights(
        sess,
        &arena,
        plan,
        is_first_stage,
        is_last_stage,
        zero_copy_proj,
        &mut scratch,
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    drop(scratch);

    if rank == 0 {
        let quant = match scale_mode {
            0 => "mxfp4_qpn",
            1 => "nvfp4_qpn2",
            2 => "fitq_t3",
            _ => "none",
        };
        info!(
            blocks = loaded_blocks.len(),
            gdp = gdp_n,
            dsa = dsa_n,
            dense = dense_n,
            moe = moe_n,
            expert_quant = quant,
            embed_sharded = embed.is_sharded(),
            lm_head_sharded,
            has_mtp = mtp.is_some(),
            zero_copy_proj,
            "loaded Mistral 5 (NemoChonk) GPU weights"
        );
    }

    let words = match model_cfg.unpadded_vocab_size {
        0 => model_cfg.vocab_size,
        real => real,
    };
    let mut weights = Mistral5Weights {
        draft_list: match mtp {
            Some(_) => DraftList::open(arena.pack_dir(), words),
            None => DraftList::default(),
        },
        _arena: arena,
        embed,
        wide_readout_logit,
        final_norm,
        lm_head_weight,
        lm_head_m8: None,
        lm_head_sharded,
        vocab_local,
        vocab_offset,
        blocks: loaded_blocks,
        mtp,
    };
    pack_mistral5_static_m8(sess, &mut weights, model_cfg, tp_size, rank, stream)?;
    Ok(weights)
}
