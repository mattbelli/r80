// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Zero-copy WeightArena projection views for tight-VRAM Mistral 5 deployments.
// Eliminates ~5 GiB/GPU of load-time GDP/DSA weight-concatenation duplication while preserving
// bit-exact FP16 GEMM math (zero unsafe, zero panic).

use anyhow::{Result, bail};
use r80_ops::tensor as ops_tensor;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSliceCopyDesc, OnecatStream, Session,
};
use r80_plan::{ModelConfig, SM70ExecutionPlan};
use r80_weights::{LoadedTensor, WeightArena};

use super::layers::gemm_fp16;
use super::types::Mistral5BlockSpec;

const GIB_U64: u64 = 1024 * 1024 * 1024;
/// Headroom floor required after load-time GDP/DSA concatenation before duplicating arena weights.
const MIN_FREE_AFTER_PROJ_CONCAT: u64 = 4 * GIB_U64;

/// Direct zero-copy WeightArena views for one GDP mixer's 6 input projections.
#[derive(Debug, Clone, Copy)]
pub(super) struct GdpArenaViews {
    pub(super) wq: DevicePtr,
    pub(super) wk: DevicePtr,
    pub(super) wv: DevicePtr,
    pub(super) wo_gate: DevicePtr,
    pub(super) w_decay: DevicePtr,
    pub(super) w_beta: DevicePtr,
    pub(super) q_dim: i32,
    pub(super) k_dim: i32,
    pub(super) v_dim: i32,
    pub(super) out_dim: i32,
    pub(super) lv: i32,
    pub(super) beta_dim: i32,
    pub(super) hidden: i32,
    pub(super) k_v_adj: bool,
    pub(super) k_v_beta_adj: bool,
    pub(super) gate_decay_adj: bool,
}

/// Output pointer & stride layout returned by GDP input projection.
pub(super) struct GdpProjLayout {
    pub(super) qkv_raw: DevicePtr,
    pub(super) qkv_stride: i32,
    pub(super) gate_z: DevicePtr,
    pub(super) z_stride: i32,
    pub(super) decay_raw: DevicePtr,
    pub(super) decay_stride: i32,
    pub(super) beta_raw: DevicePtr,
    pub(super) beta_stride: i32,
}

/// Direct zero-copy WeightArena views for one DSA mixer's Q/K/V and indexer K/W projections.
#[derive(Debug, Clone, Copy)]
pub(super) struct DsaArenaViews {
    pub(super) wq: DevicePtr,
    pub(super) wk: DevicePtr,
    pub(super) wv: DevicePtr,
    pub(super) kv_adj: bool,
    pub(super) idx_wk: DevicePtr,
    pub(super) idx_wproj: DevicePtr,
    pub(super) idx_adj: bool,
}

/// Deterministic cross-rank check: use zero-copy arena views whenever duplicating GDP + DSA
/// projections at load time would leave less than `MIN_FREE_AFTER_PROJ_CONCAT` VRAM headroom.
pub(super) fn should_use_zero_copy_proj(
    plan: &SM70ExecutionPlan,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    blocks: &[Mistral5BlockSpec],
    has_mtp: bool,
) -> bool {
    let tp = plan.tp_size.max(1);
    let h = model_cfg.hidden_size.max(1) as u64;
    let lk = (model_cfg.linear_num_key_heads / tp).max(1) as u64;
    let lv = (model_cfg.linear_num_value_heads / tp).max(1) as u64;
    let kd = model_cfg.linear_key_head_dim.max(1) as u64;
    let vd = model_cfg.linear_value_head_dim.max(1) as u64;
    let r = model_cfg.gdp_householder_rank.max(1) as u64;
    let gdp_rows = (lk * kd * (1 + r) + lv * r * vd + lv * vd + lv * (1 + r)).next_multiple_of(32);
    let n_gdp = blocks.iter().filter(|b| b.is_gdp).count() as u64;
    let n_dsa = blocks.iter().filter(|b| !b.is_gdp).count() as u64 + u64::from(has_mtp);
    let lq = (model_cfg.num_attention_heads / tp).max(1) as u64;
    let hd = model_cfg.head_dim.max(1) as u64;
    let idx_rows = model_cfg.dsa_head_dim.max(64) as u64 + model_cfg.dsa_num_heads.max(1) as u64;
    let dsa_rows = lq * hd + 2 * hd + idx_rows;
    let concat_bytes = (n_gdp * gdp_rows + n_dsa * dsa_rows) * h * 2;
    let free_after_arena = plan
        .vram
        .usable_vram_bytes
        .saturating_sub(arena.manifest.arena_bytes);
    free_after_arena < concat_bytes.saturating_add(MIN_FREE_AFTER_PROJ_CONCAT)
}

fn req_fp16_2d(arena: &WeightArena, key: &str) -> Result<(DevicePtr, usize, usize, usize)> {
    let (meta, raw) = arena.get(key)?;
    if meta.dtype != OnecatDtype::ONECAT_DTYPE_FP16 {
        bail!("Mistral5 '{key}' expected FP16, got {:?}", meta.dtype);
    }
    let (rows, cols) = match meta.shape.as_slice() {
        [r, c] | [r, 1, c] if *r > 0 && *c > 0 => (*r as usize, *c as usize),
        other => bail!("Mistral5 '{key}' expected 2D FP16 shape, got {other:?}"),
    };
    let nbytes = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("Mistral5 '{key}' byte overflow"))?;
    check_meta_len(meta, key, nbytes)?;
    Ok((DevicePtr::from_raw(raw), rows, cols, nbytes))
}

fn check_meta_len(meta: &LoadedTensor, key: &str, need: usize) -> Result<()> {
    if (meta.nbytes as usize) < need {
        bail!("Mistral5 '{key}' nbytes={} < {need}", meta.nbytes);
    }
    Ok(())
}

#[inline]
fn is_adjacent(a: DevicePtr, a_bytes: usize, b: DevicePtr) -> bool {
    a.as_u64()
        .checked_add(a_bytes as u64)
        .is_some_and(|end| end == b.as_u64())
}

pub(super) fn resolve_gdp_arena_views(arena: &WeightArena, ap: &str) -> Result<GdpArenaViews> {
    let (wq, q_r, h, _) = req_fp16_2d(arena, &format!("{ap}.wq.weight"))?;
    let (wk, k_r, hk, k_b) = req_fp16_2d(arena, &format!("{ap}.wk.weight"))?;
    let (wv, v_r, hv, v_b) = req_fp16_2d(arena, &format!("{ap}.wv.weight"))?;
    let (wo_gate, g_r, hg, g_b) = req_fp16_2d(arena, &format!("{ap}.wo_gate.weight"))?;
    let (w_decay, d_r, hd, _) = req_fp16_2d(arena, &format!("{ap}.w_decay.weight"))?;
    let (w_beta, b_r, hb, _) = req_fp16_2d(arena, &format!("{ap}.w_beta.weight"))?;
    if hk != h || hv != h || hg != h || hd != h || hb != h {
        bail!("Mistral5 GDP '{ap}' hidden_size mismatch across input projections");
    }
    let k_v_adj = is_adjacent(wk, k_b, wv);
    let k_v_beta_adj = k_v_adj && is_adjacent(wv, v_b, w_beta);
    let gate_decay_adj = is_adjacent(wo_gate, g_b, w_decay);
    Ok(GdpArenaViews {
        wq,
        wk,
        wv,
        wo_gate,
        w_decay,
        w_beta,
        q_dim: q_r as i32,
        k_dim: k_r as i32,
        v_dim: v_r as i32,
        out_dim: g_r as i32,
        lv: d_r as i32,
        beta_dim: b_r as i32,
        hidden: h as i32,
        k_v_adj,
        k_v_beta_adj,
        gate_decay_adj,
    })
}

pub(super) fn resolve_dsa_arena_views(arena: &WeightArena, ap: &str) -> Result<DsaArenaViews> {
    let (wq, _, h, _) = req_fp16_2d(arena, &format!("{ap}.wq.weight"))?;
    let (wk, _, hk, k_b) = req_fp16_2d(arena, &format!("{ap}.wk.weight"))?;
    let (wv, _, hv, _) = req_fp16_2d(arena, &format!("{ap}.wv.weight"))?;
    let ip = format!("{ap}.indexer");
    let (idx_wk, _, hik, ik_b) = req_fp16_2d(arena, &format!("{ip}.wk.weight"))?;
    let (idx_wproj, _, hiw, _) = req_fp16_2d(arena, &format!("{ip}.weights_proj.weight"))?;
    if hk != h || hv != h || hik != h || hiw != h {
        bail!("Mistral5 DSA '{ap}' hidden_size mismatch across input projections");
    }
    Ok(DsaArenaViews {
        wq,
        wk,
        wv,
        kv_adj: is_adjacent(wk, k_b, wv),
        idx_wk,
        idx_wproj,
        idx_adj: is_adjacent(idx_wk, ik_b, idx_wproj),
    })
}

/// Projects GDP `[q, k, v, gate_z, decay, beta]` directly from WeightArena with zero weight copies.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_gdp_zero_copy(
    sess: &Session,
    v: &GdpArenaViews,
    norm1: DevicePtr,
    d_qkv_gate: &DeviceBuffer,
    d_conv_scratch: &DeviceBuffer,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<GdpProjLayout> {
    let conv_dim = v.q_dim + v.k_dim + v.v_dim;
    let m = num_tokens as usize;
    let at = |buf: &DeviceBuffer, elems: usize| DeviceMutPtr::from_buf_offset(buf, elems * 2);

    if num_tokens == 1 {
        gemm_fp16(
            sess,
            norm1,
            v.wq,
            at(d_qkv_gate, 0),
            1,
            v.q_dim,
            v.hidden,
            false,
            stream,
        )?;
        if v.k_v_beta_adj {
            gemm_fp16(
                sess,
                norm1,
                v.wk,
                at(d_qkv_gate, v.q_dim as usize),
                1,
                v.k_dim + v.v_dim + v.beta_dim,
                v.hidden,
                false,
                stream,
            )?;
            let z_off = (conv_dim + v.beta_dim) as usize;
            let d_off = z_off + (v.out_dim as usize);
            if v.gate_decay_adj {
                gemm_fp16(
                    sess,
                    norm1,
                    v.wo_gate,
                    at(d_qkv_gate, z_off),
                    1,
                    v.out_dim + v.lv,
                    v.hidden,
                    false,
                    stream,
                )?;
            } else {
                gemm_fp16(
                    sess,
                    norm1,
                    v.wo_gate,
                    at(d_qkv_gate, z_off),
                    1,
                    v.out_dim,
                    v.hidden,
                    false,
                    stream,
                )?;
                gemm_fp16(
                    sess,
                    norm1,
                    v.w_decay,
                    at(d_qkv_gate, d_off),
                    1,
                    v.lv,
                    v.hidden,
                    false,
                    stream,
                )?;
            }
            return Ok(GdpProjLayout {
                qkv_raw: DevicePtr::from_buf(d_qkv_gate),
                qkv_stride: conv_dim,
                gate_z: DevicePtr::from_buf_offset(d_qkv_gate, z_off * 2),
                z_stride: v.out_dim,
                decay_raw: DevicePtr::from_buf_offset(d_qkv_gate, d_off * 2),
                decay_stride: v.lv,
                beta_raw: DevicePtr::from_buf_offset(d_qkv_gate, (conv_dim as usize) * 2),
                beta_stride: v.beta_dim,
            });
        }
        let k_off = v.q_dim as usize;
        let v_off = (v.q_dim + v.k_dim) as usize;
        let z_off = conv_dim as usize;
        let d_off = z_off + (v.out_dim as usize);
        let b_off = d_off + (v.lv as usize);
        if v.k_v_adj {
            gemm_fp16(
                sess,
                norm1,
                v.wk,
                at(d_qkv_gate, k_off),
                1,
                v.k_dim + v.v_dim,
                v.hidden,
                false,
                stream,
            )?;
        } else {
            gemm_fp16(
                sess,
                norm1,
                v.wk,
                at(d_qkv_gate, k_off),
                1,
                v.k_dim,
                v.hidden,
                false,
                stream,
            )?;
            gemm_fp16(
                sess,
                norm1,
                v.wv,
                at(d_qkv_gate, v_off),
                1,
                v.v_dim,
                v.hidden,
                false,
                stream,
            )?;
        }
        gemm_fp16(
            sess,
            norm1,
            v.wo_gate,
            at(d_qkv_gate, z_off),
            1,
            v.out_dim,
            v.hidden,
            false,
            stream,
        )?;
        gemm_fp16(
            sess,
            norm1,
            v.w_decay,
            at(d_qkv_gate, d_off),
            1,
            v.lv,
            v.hidden,
            false,
            stream,
        )?;
        gemm_fp16(
            sess,
            norm1,
            v.w_beta,
            at(d_qkv_gate, b_off),
            1,
            v.beta_dim,
            v.hidden,
            false,
            stream,
        )?;
        return Ok(GdpProjLayout {
            qkv_raw: DevicePtr::from_buf(d_qkv_gate),
            qkv_stride: conv_dim,
            gate_z: DevicePtr::from_buf_offset(d_qkv_gate, z_off * 2),
            z_stride: v.out_dim,
            decay_raw: DevicePtr::from_buf_offset(d_qkv_gate, d_off * 2),
            decay_stride: v.lv,
            beta_raw: DevicePtr::from_buf_offset(d_qkv_gate, b_off * 2),
            beta_stride: v.beta_dim,
        });
    }

    // M > 1: project Q and K/V into temporary d_conv_scratch, then pack row-interleaved [M, conv_dim]
    // into d_qkv_gate; project gate_z, decay, and beta directly into contiguous tail slices of d_qkv_gate.
    let q_elems = m * (v.q_dim as usize);
    gemm_fp16(
        sess,
        norm1,
        v.wq,
        at(d_conv_scratch, 0),
        num_tokens,
        v.q_dim,
        v.hidden,
        false,
        stream,
    )?;
    if v.k_v_adj {
        gemm_fp16(
            sess,
            norm1,
            v.wk,
            at(d_conv_scratch, q_elems),
            num_tokens,
            v.k_dim + v.v_dim,
            v.hidden,
            false,
            stream,
        )?;
    } else {
        gemm_fp16(
            sess,
            norm1,
            v.wk,
            at(d_conv_scratch, q_elems),
            num_tokens,
            v.k_dim,
            v.hidden,
            false,
            stream,
        )?;
        gemm_fp16(
            sess,
            norm1,
            v.wv,
            at(d_conv_scratch, q_elems + m * (v.k_dim as usize)),
            num_tokens,
            v.v_dim,
            v.hidden,
            false,
            stream,
        )?;
    }

    let copy_cols = |src_elems: usize, cols: i32, dst_col_off: i32| -> Result<()> {
        let cp = OnecatSliceCopyDesc {
            src: DevicePtr::from_buf_offset(d_conv_scratch, src_elems * 2).as_ptr(),
            dst: d_qkv_gate.as_mut_ptr(),
            num_rows: num_tokens,
            copy_cols: cols,
            src_stride: cols,
            src_col_off: 0,
            dst_stride: conv_dim,
            dst_col_off,
        };
        ops_tensor::tensor_slice_copy_fp16(&cp, stream)
    };
    copy_cols(0, v.q_dim, 0)?;
    if v.k_v_adj {
        copy_cols(q_elems, v.k_dim + v.v_dim, v.q_dim)?;
    } else {
        copy_cols(q_elems, v.k_dim, v.q_dim)?;
        copy_cols(q_elems + m * (v.k_dim as usize), v.v_dim, v.q_dim + v.k_dim)?;
    }

    let z_elems = m * (conv_dim as usize);
    let d_elems = z_elems + m * (v.out_dim as usize);
    let b_elems = d_elems + m * (v.lv as usize);
    gemm_fp16(
        sess,
        norm1,
        v.wo_gate,
        at(d_qkv_gate, z_elems),
        num_tokens,
        v.out_dim,
        v.hidden,
        false,
        stream,
    )?;
    gemm_fp16(
        sess,
        norm1,
        v.w_decay,
        at(d_qkv_gate, d_elems),
        num_tokens,
        v.lv,
        v.hidden,
        false,
        stream,
    )?;
    gemm_fp16(
        sess,
        norm1,
        v.w_beta,
        at(d_qkv_gate, b_elems),
        num_tokens,
        v.beta_dim,
        v.hidden,
        false,
        stream,
    )?;

    Ok(GdpProjLayout {
        qkv_raw: DevicePtr::from_buf(d_qkv_gate),
        qkv_stride: conv_dim,
        gate_z: DevicePtr::from_buf_offset(d_qkv_gate, z_elems * 2),
        z_stride: v.out_dim,
        decay_raw: DevicePtr::from_buf_offset(d_qkv_gate, d_elems * 2),
        decay_stride: v.lv,
        beta_raw: DevicePtr::from_buf_offset(d_qkv_gate, b_elems * 2),
        beta_stride: v.beta_dim,
    })
}

/// Projects DSA `[wk, wv]` directly from WeightArena into `d_dsa_qkv` and returns
/// `(k_ptr, v_ptr, kv_row_stride)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_dsa_kv_zero_copy(
    sess: &Session,
    v: &DsaArenaViews,
    normed_attn: DevicePtr,
    d_dsa_qkv: &DeviceBuffer,
    num_tokens: i32,
    head_dim: i32,
    hidden: i32,
    stream: OnecatStream,
) -> Result<(*const std::ffi::c_void, *const std::ffi::c_void, i32)> {
    if v.kv_adj {
        gemm_fp16(
            sess,
            normed_attn,
            v.wk,
            DeviceMutPtr::from_buf(d_dsa_qkv),
            num_tokens,
            2 * head_dim,
            hidden,
            false,
            stream,
        )?;
        return Ok((
            d_dsa_qkv.as_ptr(),
            DevicePtr::from_buf_offset(d_dsa_qkv, (head_dim as usize) * 2).as_ptr(),
            2 * head_dim,
        ));
    }
    let k_bytes = (num_tokens as usize) * (head_dim as usize) * 2;
    gemm_fp16(
        sess,
        normed_attn,
        v.wk,
        DeviceMutPtr::from_buf(d_dsa_qkv),
        num_tokens,
        head_dim,
        hidden,
        false,
        stream,
    )?;
    gemm_fp16(
        sess,
        normed_attn,
        v.wv,
        DeviceMutPtr::from_buf_offset(d_dsa_qkv, k_bytes),
        num_tokens,
        head_dim,
        hidden,
        false,
        stream,
    )?;
    Ok((
        d_dsa_qkv.as_ptr(),
        DevicePtr::from_buf_offset(d_dsa_qkv, k_bytes).as_ptr(),
        head_dim,
    ))
}

/// Resolves DSA QKV projections (fused buffer or zero-copy WeightArena views) and returns
/// `(q_src_in_qkv, k_ptr, v_ptr, kv_stride)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_dsa_qkv_unfused(
    sess: &Session,
    wqkv: Option<&DeviceBuffer>,
    zero_copy: Option<&DsaArenaViews>,
    normed_attn: DevicePtr,
    d_dsa_out: &DeviceBuffer,
    d_dsa_qkv: &DeviceBuffer,
    num_tokens: i32,
    local_q_dim: i32,
    head_dim: i32,
    h: i32,
    stream: OnecatStream,
) -> Result<(bool, *const std::ffi::c_void, *const std::ffi::c_void, i32)> {
    let kv_dim = 2 * head_dim;
    if let Some(wqkv_buf) = wqkv {
        if num_tokens == 1 {
            let total_qkv = local_q_dim + kv_dim;
            gemm_fp16(
                sess,
                normed_attn,
                DevicePtr::from_buf(wqkv_buf),
                DeviceMutPtr::from_buf(d_dsa_qkv),
                1,
                total_qkv,
                h,
                false,
                stream,
            )?;
            return Ok((
                true,
                DevicePtr::from_buf_offset(d_dsa_qkv, (local_q_dim as usize) * 2).as_ptr(),
                DevicePtr::from_buf_offset(d_dsa_qkv, ((local_q_dim + head_dim) as usize) * 2)
                    .as_ptr(),
                total_qkv,
            ));
        }
        gemm_fp16(
            sess,
            normed_attn,
            DevicePtr::from_buf(wqkv_buf),
            DeviceMutPtr::from_buf(d_dsa_out),
            num_tokens,
            local_q_dim,
            h,
            false,
            stream,
        )?;
        gemm_fp16(
            sess,
            normed_attn,
            DevicePtr::from_buf_offset(wqkv_buf, (local_q_dim as usize) * (h as usize) * 2),
            DeviceMutPtr::from_buf(d_dsa_qkv),
            num_tokens,
            kv_dim,
            h,
            false,
            stream,
        )?;
        return Ok((
            false,
            d_dsa_qkv.as_ptr(),
            DevicePtr::from_buf_offset(d_dsa_qkv, (head_dim as usize) * 2).as_ptr(),
            kv_dim,
        ));
    }
    let Some(zc) = zero_copy else {
        bail!("Mistral5 DSA missing wqkv and zero_copy views");
    };
    gemm_fp16(
        sess,
        normed_attn,
        zc.wq,
        DeviceMutPtr::from_buf(d_dsa_out),
        num_tokens,
        local_q_dim,
        h,
        false,
        stream,
    )?;
    let (kp, vp, kvs) = project_dsa_kv_zero_copy(
        sess,
        zc,
        normed_attn,
        d_dsa_qkv,
        num_tokens,
        head_dim,
        h,
        stream,
    )?;
    Ok((false, kp, vp, kvs))
}

/// Projects DSA indexer `[wk, weights_proj]` from fused buffer or zero-copy arena views.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_dsa_idx_kw(
    sess: &Session,
    wk_weights_proj: Option<&DeviceBuffer>,
    zero_copy: Option<&DsaArenaViews>,
    normed_attn: DevicePtr,
    d_idx_kw: &DeviceBuffer,
    w_raw_mut: DeviceMutPtr,
    num_tokens: i32,
    idx_dim: i32,
    idx_heads: i32,
    h: i32,
    stream: OnecatStream,
) -> Result<()> {
    let (wk_ptr, wp_ptr, adj) = if let Some(buf) = wk_weights_proj {
        (
            DevicePtr::from_buf(buf),
            DevicePtr::from_buf_offset(buf, (idx_dim as usize) * (h as usize) * 2),
            true,
        )
    } else if let Some(zc) = zero_copy {
        (zc.idx_wk, zc.idx_wproj, zc.idx_adj)
    } else {
        bail!("Mistral5 DSA indexer missing wk_weights_proj");
    };
    if num_tokens == 1 && adj {
        gemm_fp16(
            sess,
            normed_attn,
            wk_ptr,
            DeviceMutPtr::from_buf(d_idx_kw),
            1,
            idx_dim + idx_heads,
            h,
            false,
            stream,
        )
    } else {
        gemm_fp16(
            sess,
            normed_attn,
            wk_ptr,
            DeviceMutPtr::from_buf(d_idx_kw),
            num_tokens,
            idx_dim,
            h,
            false,
            stream,
        )?;
        gemm_fp16(
            sess,
            normed_attn,
            wp_ptr,
            w_raw_mut,
            num_tokens,
            idx_heads,
            h,
            false,
            stream,
        )
    }
}
