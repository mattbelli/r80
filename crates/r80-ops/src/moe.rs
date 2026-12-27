// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for MoE routers, fused/skinny FP8 MoE, and MXFP4 QPN MoE ops.

use anyhow::Result;
use r80_sys::ffi::{
    OnecatMoeFusedDesc, OnecatMoeGgufDesc, OnecatMoeMxfp4ForwardDesc, OnecatMoeMxfp4PrepackDesc,
    OnecatMoeRouterDesc, OnecatMoeRouterPlanDesc, OnecatMoeRouterSqrtSpDesc,
    OnecatMoeSkinnyPrefillDesc, OnecatMoeSkinnyW2Desc, OnecatMoeSkinnyW13Desc, OnecatMoeWna16Desc,
    OnecatStream,
};
use r80_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use r80_sys::ffi::{
    OnecatFitqRelu2Expert, OnecatMoeActivation, OnecatMoeDenseDesc, OnecatMoeDenseSoftcapDesc,
    OnecatMoeFitqDesc, OnecatMoeFitqRelu2Desc, OnecatMoeMxfp4LatentDesc, OnecatMoeMxfp4MarlinDesc,
    OnecatMoeNvfp4GroupedDesc, OnecatMoeNvfp4PrepackDesc, OnecatMoeNvfp4SoftcapDesc,
    OnecatMoeSkinnyNvfp4W2Desc, OnecatMoeSkinnyNvfp4W13Desc,
};

// ============================================================================
// Descriptor-Based Routers & Fused MoE
// ============================================================================

#[inline]
pub fn moe_router_topk(desc: &OnecatMoeRouterDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_topk(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fused_forward(
    sess: &Session,
    desc: &OnecatMoeFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fused_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fused_forward_fp32(
    sess: &Session,
    desc: &OnecatMoeFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fused_forward_fp32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fp8_block128_prefill(
    sess: &Session,
    desc: &OnecatMoeFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fp8_block128_prefill(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_wna16_forward(
    sess: &Session,
    desc: &OnecatMoeWna16Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_wna16_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_gguf_forward(
    sess: &Session,
    desc: &OnecatMoeGgufDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_gguf_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_nvfp4_qpn_prepack(desc: &OnecatMoeNvfp4PrepackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_nvfp4_qpn_prepack(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_nvfp4_w13_swiglu(
    desc: &OnecatMoeSkinnyNvfp4W13Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_nvfp4_w13_swiglu(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_nvfp4_w2(desc: &OnecatMoeSkinnyNvfp4W2Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_nvfp4_w2(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_nvfp4_grouped_forward(
    sess: &Session,
    desc: &OnecatMoeNvfp4GroupedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_nvfp4_grouped_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_dense_forward(
    sess: &Session,
    desc: &OnecatMoeDenseDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_dense_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fp16_geglu_forward(
    sess: &Session,
    desc: &OnecatMoeDenseDesc,
    per_expert_scale: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_fp16_geglu_forward(
            sess.raw(),
            desc,
            per_expert_scale.as_typed_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_nvfp4_softcap_forward(
    sess: &Session,
    desc: &OnecatMoeNvfp4SoftcapDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_nvfp4_softcap_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_dense_softcap_forward(
    sess: &Session,
    desc: &OnecatMoeDenseSoftcapDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_dense_softcap_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

// ============================================================================
// Skinny FP8 QPN8 MoE & Fused Router+SharedUp Plan
// ============================================================================

#[inline]
pub fn moe_fp8_qpn8_prepack(
    src_qweight: DevicePtr,
    dst_qcodes: DeviceMutPtr,
    num_experts: i32,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_fp8_qpn8_prepack(
            src_qweight.as_ptr(),
            dst_qcodes.as_mut_ptr(),
            num_experts,
            n,
            k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_fp8_prescale_f32_to_f16(
    src_scale_inv: DevicePtr,
    dst_scale_f16: DeviceMutPtr,
    count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_fp8_prescale_f32_to_f16(
            src_scale_inv.as_typed_ptr::<f32>(),
            dst_scale_f16.as_mut_ptr(),
            count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_w13_silu(desc: &OnecatMoeSkinnyW13Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_w13_silu(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_w2_fused(desc: &OnecatMoeSkinnyW2Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_w2_fused(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_w2_fused_hcx(
    desc: &OnecatMoeSkinnyW2Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_w2_fused_hcx(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_prefill(
    desc: &OnecatMoeSkinnyPrefillDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_prefill(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn router_pack_fp16_weights(
    src_rw: DevicePtr,
    dst_rw: DeviceMutPtr,
    src_sw: DevicePtr,
    dst_sw: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_router_pack_fp16_weights(
            src_rw.as_ptr(),
            dst_rw.as_mut_ptr(),
            src_sw.as_ptr(),
            dst_sw.as_mut_ptr(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_router_plan_shared_up(
    desc: &OnecatMoeRouterPlanDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_plan_shared_up(desc, stream) })?;
    Ok(())
}

// ============================================================================
// MXFP4 QPN MoE & SqrtSoftplus Routers
// ============================================================================

#[inline]
pub fn moe_mxfp4_qpn_prepack(
    sess: &Session,
    desc: &OnecatMoeMxfp4PrepackDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_prepack(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_forward_fp32(
    sess: &Session,
    desc: &OnecatMoeMxfp4ForwardDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_forward_fp32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_forward_overlap_fp32(
    sess: &Session,
    desc: &OnecatMoeMxfp4ForwardDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_forward_overlap_fp32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_latent_forward(
    desc: &OnecatMoeMxfp4LatentDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_latent_forward(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_router_topk_sqrtsoftplus_fp32(
    desc: &OnecatMoeRouterSqrtSpDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_topk_sqrtsoftplus_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_router_gemv_topk_sqrtsoftplus_fp32(
    desc: &OnecatMoeRouterSqrtSpDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(desc, stream) })?;
    Ok(())
}

// ============================================================================
// FITQ 1.0 Trellis MoE & Marlin MXFP4 Fast Decode (SM80+)
// ============================================================================

/// Scratch for [`moe_fitq_forward`] with every step of up to `max_tokens` tokens, with `is_decode`
/// of up to 64. `down_code` and `shared_gu_suh` as in the descriptors of these steps.
#[inline]
pub fn moe_fitq_workspace_bytes(
    max_tokens: i32,
    hidden_size: i32,
    intermediate_size: i32,
    top_k: i32,
    num_local_experts: i32,
    down_code: i32,
    shared_gu_suh: bool,
) -> Result<usize> {
    let mut out_bytes: usize = 0;
    check(unsafe {
        ffi::onecat_moe_fitq_workspace_bytes(
            max_tokens,
            hidden_size,
            intermediate_size,
            top_k,
            num_local_experts,
            down_code,
            shared_gu_suh,
            &mut out_bytes,
        )
    })?;
    Ok(out_bytes)
}

#[inline]
pub fn moe_fitq_forward(
    sess: &Session,
    desc: &OnecatMoeFitqDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fitq_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Scratch for [`moe_fitq_relu2_forward`] at up to `max_tokens` tokens.
#[inline]
pub fn moe_fitq_relu2_workspace_bytes(
    max_tokens: i32,
    hidden_size: i32,
    max_inter: i32,
    top_k: i32,
    num_experts: i32,
) -> Result<usize> {
    let mut out_bytes: usize = 0;
    check(unsafe {
        ffi::onecat_moe_fitq_relu2_workspace_bytes(
            max_tokens,
            hidden_size,
            max_inter,
            top_k,
            num_experts,
            &mut out_bytes,
        )
    })?;
    Ok(out_bytes)
}

/// FITQ clamped-ReLU^2 latent MoE with per-expert widths.
#[inline]
pub fn moe_fitq_relu2_forward(
    sess: &Session,
    desc: &OnecatMoeFitqRelu2Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fitq_relu2_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_marlin_gemm(
    sess: &Session,
    desc: &OnecatMoeMxfp4MarlinDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_marlin_gemm(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_marlin_ksum(
    partials_fp32: DevicePtr,
    out_bf16: DeviceMutPtr,
    k_split: i32,
    num_slots: i32,
    n: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_mxfp4_marlin_ksum(
            partials_fp32.as_ptr() as *const f32,
            out_bf16.as_mut_ptr(),
            k_split,
            num_slots,
            n,
            stream,
        )
    })?;
    Ok(())
}
