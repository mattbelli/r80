// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for Sinkhorn hyper-connections (mHC) and N-gram embedding ops.

use anyhow::Result;
use r80_sys::ffi::{
    OnecatHcCollapseExpandDesc, OnecatHcMixesDesc, OnecatHcTransitionDesc, OnecatNgramGateDesc,
    OnecatStream,
};
use r80_sys::{Comm, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn hc_init_fp32(
    embed_fp16: DevicePtr,
    hidden_fp32: DeviceMutPtr,
    pre_fp32: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_init_fp32(
            embed_fp16.as_ptr(),
            hidden_fp32.as_typed_mut_ptr::<f32>(),
            pre_fp32.as_typed_mut_ptr::<f32>(),
            num_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn hc_mixes_fp32(desc: &OnecatHcMixesDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_mixes_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_collapse_norm_fp16(
    desc: &OnecatHcCollapseExpandDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hc_collapse_norm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_expand_fp32(desc: &OnecatHcCollapseExpandDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_expand_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_expand_and_mixes_fp32(desc: &OnecatHcTransitionDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_expand_and_mixes_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_mixes_split80_fp32(desc: &OnecatHcMixesDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_mixes_split80_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_transition_fp32(desc: &OnecatHcTransitionDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_transition_fp32(desc, stream) })?;
    Ok(())
}

/// Most rows of a step that the two calls below take (`ONECAT_HC_BESIDE_MAX_TOKENS`).
pub const HC_BESIDE_MAX_TOKENS: i32 = 64;

/// `hc_transition_fp32` without the mixes for the transition after it.
#[inline]
pub fn hc_transition_streams_fp32(
    desc: &OnecatHcTransitionDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hc_transition_streams_fp32(desc, stream) })?;
    Ok(())
}

/// The mixes that `hc_transition_streams_fp32` left out. Runs behind it, on any stream.
#[inline]
pub fn hc_transition_mixes_fp32(desc: &OnecatHcTransitionDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_transition_mixes_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn comm_ll_ar_mhc_transition_fp32(
    comm: &Comm,
    desc: &OnecatHcTransitionDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_ll_ar_mhc_transition_fp32(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ngram_embed_decode_rows_fp16(
    raw_rows: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_rows: i32,
    row_bias: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_ngram_embed_decode_rows_fp16(
            raw_rows.as_typed_ptr::<u8>(),
            out_fp16.as_mut_ptr(),
            num_rows,
            row_bias,
            stream,
        )
    })?;
    Ok(())
}

/// Bytes per token of the sums that `ngram_embed_gate_sums_fp32` writes: four for each of the four
/// keys. The FP16 values of all tokens follow the sums of all tokens.
pub const NGRAM_GATE_SUM_BYTES: usize = 4 * 16;

/// Bytes per token of the buffer the cards sum up (as FP32) between `ngram_embed_gate_sums_fp32`
/// and `ngram_embed_gate_fp32`: the sums, then one FP16 value.
pub const fn ngram_gate_exchange_bytes(hidden_size: usize) -> usize {
    NGRAM_GATE_SUM_BYTES + hidden_size * 2
}

#[inline]
pub fn ngram_embed_gate_sums_fp32(desc: &OnecatNgramGateDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_ngram_embed_gate_sums_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ngram_embed_gate_fp32(desc: &OnecatNgramGateDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_ngram_embed_gate_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tensor_add_fp32_fp16(
    a_fp32: DevicePtr,
    b_fp16: DevicePtr,
    out_fp32: DeviceMutPtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_tensor_add_fp32_fp16(
            a_fp32.as_typed_ptr::<f32>(),
            b_fp16.as_ptr(),
            out_fp32.as_typed_mut_ptr::<f32>(),
            numel,
            stream,
        )
    })?;
    Ok(())
}
