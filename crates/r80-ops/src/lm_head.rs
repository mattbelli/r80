// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for LM-Head, bounded INT8/INT4/NVFP4 argmax, and ID remap ops.

use anyhow::Result;
use r80_sys::ffi::{
    OnecatBoundedLmHeadDesc, OnecatGemmSm8LmHeadDesc, OnecatLmHeadQpnDesc,
    OnecatNvfp4ArgmaxRemapDesc, OnecatStream,
};
use r80_sys::{Session, check, ffi};

pub use r80_sys::ffi::OnecatGemmSm8LmHeadDesc as Sm8LmHeadDesc;

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn argmax_fp16(
    logits: DevicePtr,
    out_token_ids: DeviceMutPtr,
    batch_size: i32,
    vocab_size: i32,
    logits_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_argmax_fp16(
            logits.as_ptr(),
            out_token_ids.as_typed_mut_ptr::<i32>(),
            batch_size,
            vocab_size,
            logits_fp32,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn local_argmax_fp16(
    logits: DevicePtr,
    out_max_vals: DeviceMutPtr,
    out_max_ids: DeviceMutPtr,
    batch_size: i32,
    local_vocab_size: i32,
    vocab_offset: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_local_argmax_fp16(
            logits.as_ptr(),
            out_max_vals.as_typed_mut_ptr::<f32>(),
            out_max_ids.as_typed_mut_ptr::<i32>(),
            batch_size,
            local_vocab_size,
            vocab_offset,
            stream,
        )
    })?;
    Ok(())
}

/// Rows of a vocabulary shard to draw words from: `batch_size` rows of `local_vocab_size` scores,
/// one temperature and seed per `rows_per_seq` rows, one text position per row.
pub struct GumbelRows {
    pub logits: DevicePtr,
    pub temperatures: DevicePtr,
    pub seeds: DevicePtr,
    pub positions: DevicePtr,
    pub rows_per_seq: i32,
    pub batch_size: i32,
    pub local_vocab_size: i32,
    pub vocab_offset: i32,
}

/// Largest `score / temperature + Gumbel noise` per row of a vocabulary shard (SM80 only).
#[inline]
pub fn local_gumbel_argmax_fp16(
    rows: &GumbelRows,
    out_max_vals: DeviceMutPtr,
    out_max_ids: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_local_gumbel_argmax_fp16(
            rows.logits.as_ptr(),
            rows.temperatures.as_typed_ptr::<f32>(),
            rows.seeds.as_typed_ptr::<u64>(),
            rows.positions.as_typed_ptr::<i32>(),
            rows.rows_per_seq,
            out_max_vals.as_typed_mut_ptr::<f32>(),
            out_max_ids.as_typed_mut_ptr::<i32>(),
            rows.batch_size,
            rows.local_vocab_size,
            rows.vocab_offset,
            stream,
        )
    })?;
    Ok(())
}

/// First of three calls that draw from the nucleus (top-p) of a sharded head, SM80 only. Per row:
/// `[ONECAT_NUCLEUS_WORDS][noisy score, score, word]`, to be gathered over the ranks.
#[inline]
pub fn local_gumbel_topk_fp16(
    rows: &GumbelRows,
    out_packed: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_local_gumbel_topk_fp16(
            rows.logits.as_ptr(),
            rows.temperatures.as_typed_ptr::<f32>(),
            rows.seeds.as_typed_ptr::<u64>(),
            rows.positions.as_typed_ptr::<i32>(),
            rows.rows_per_seq,
            out_packed.as_typed_mut_ptr::<i32>(),
            rows.batch_size,
            rows.local_vocab_size,
            rows.vocab_offset,
            stream,
        )
    })?;
    Ok(())
}

/// Second call: the first words of all ranks together, and what this rank holds of the
/// probability above each of them (`[ONECAT_NUCLEUS_WORDS + 1]` per row, to be gathered).
#[inline]
pub fn nucleus_mass_fp16(
    rows: &GumbelRows,
    gathered: DevicePtr,
    world_size: i32,
    out_words: DeviceMutPtr,
    out_mass: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_nucleus_mass_fp16(
            rows.logits.as_ptr(),
            gathered.as_typed_ptr::<i32>(),
            rows.temperatures.as_typed_ptr::<f32>(),
            rows.rows_per_seq,
            out_words.as_typed_mut_ptr::<i32>(),
            out_mass.as_typed_mut_ptr::<f32>(),
            world_size,
            rows.batch_size,
            rows.local_vocab_size,
            stream,
        )
    })?;
    Ok(())
}

/// What the ranks gathered for [`nucleus_pick`].
pub struct NucleusRows {
    pub words: DevicePtr,
    /// `[world][rows][ONECAT_NUCLEUS_WORDS + 1]`.
    pub mass: DevicePtr,
    pub top_ps: DevicePtr,
    pub rows_per_seq: i32,
    pub world_size: i32,
    pub batch_size: i32,
}

/// Third call: per row the first word with less than `top_p` of the probability above it.
#[inline]
pub fn nucleus_pick(
    rows: &NucleusRows,
    out_token_ids: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_nucleus_pick(
            rows.words.as_typed_ptr::<i32>(),
            rows.mass.as_typed_ptr::<f32>(),
            rows.top_ps.as_typed_ptr::<f32>(),
            rows.rows_per_seq,
            out_token_ids.as_typed_mut_ptr::<i32>(),
            rows.world_size,
            rows.batch_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn reduce_local_argmax(
    gathered_vals: DevicePtr,
    gathered_ids: DevicePtr,
    out_token_ids: DeviceMutPtr,
    world_size: i32,
    batch_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_reduce_local_argmax(
            gathered_vals.as_typed_ptr::<f32>(),
            gathered_ids.as_typed_ptr::<i32>(),
            out_token_ids.as_typed_mut_ptr::<i32>(),
            world_size,
            batch_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn remap_ids_i32(
    ids: DeviceMutPtr,
    vocab_map: DevicePtr,
    count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_remap_ids_i32(
            ids.as_typed_mut_ptr::<i32>(),
            vocab_map.as_typed_ptr::<i32>(),
            count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn quantize_fp16_to_int8_g128_bounded(
    w_fp16: DevicePtr,
    w_i8: DeviceMutPtr,
    s_g128_fp16: DeviceMutPtr,
    e_row_l2: DeviceMutPtr,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_quantize_fp16_to_int8_g128_bounded(
            w_fp16.as_ptr(),
            w_i8.as_mut_ptr(),
            s_g128_fp16.as_mut_ptr(),
            e_row_l2.as_typed_mut_ptr::<f32>(),
            n,
            k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn bounded_int8_lm_head_phase1(
    desc: &OnecatBoundedLmHeadDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_bounded_int8_lm_head_phase1(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn bounded_int8_lm_head_phase2(
    desc: &OnecatBoundedLmHeadDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_bounded_int8_lm_head_phase2(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn local_argmax_remap_fp16(
    logits: DevicePtr,
    vocab_map: DevicePtr,
    out_packed: DeviceMutPtr,
    num_rows: i32,
    vocab_local: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_local_argmax_remap_fp16(
            logits.as_ptr(),
            vocab_map.as_typed_ptr::<i32>(),
            out_packed.as_mut_ptr(),
            num_rows,
            vocab_local,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn reduce_packed_argmax(
    gather_packed: DevicePtr,
    out_ids: DeviceMutPtr,
    tp_size: i32,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_reduce_packed_argmax(
            gather_packed.as_ptr(),
            out_ids.as_typed_mut_ptr::<i32>(),
            tp_size,
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn nvfp4_gemm_qpn2_m1_argmax_remap(
    sess: &Session,
    desc: &OnecatNvfp4ArgmaxRemapDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_qpn2_m1_argmax_remap(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int8_qpn8_argmax_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int8_qpn8_argmax_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int8_qpn8_certify_fp16_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int8_qpn8_certify_fp16_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int8_qpn8_hot_argmax_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int8_qpn8_hot_argmax_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int4_qpn4_argmax_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int4_qpn4_argmax_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int4_qpn4_hot_argmax_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int4_qpn4_hot_argmax_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int4_qpn4_certify_fp16_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int4_qpn4_certify_fp16_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int4_qpn4_topk_sm70(
    desc: &OnecatLmHeadQpnDesc,
    top_k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int4_qpn4_topk_sm70(desc, top_k, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int8_qpn8_topk_sm70(
    desc: &OnecatLmHeadQpnDesc,
    top_k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int8_qpn8_topk_sm70(desc, top_k, stream) })?;
    Ok(())
}

/// Lock-free sign-magnitude INT8 LM-Head GEMM (BF16 TensorCore, SM80+).
#[inline]
pub fn gemm_sm8_lm_head(
    sess: &Session,
    desc: &OnecatGemmSm8LmHeadDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_sm8_lm_head(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Arguments for packing sign-magnitude INT8 LM-head weights and BF16 group scales.
#[derive(Debug, Copy, Clone)]
pub struct Sm8PackWeightsArgs {
    pub q_sm8: DevicePtr,
    pub scales_bf16: DevicePtr,
    pub out_weight_packed: DeviceMutPtr,
    pub out_scales_packed: DeviceMutPtr,
    pub n: i32,
    pub k: i32,
    pub num_groups: i32,
}

#[inline]
pub fn gemm_sm8_pack_weights(args: &Sm8PackWeightsArgs, stream: OnecatStream) -> Result<()> {
    check(unsafe {
        ffi::onecat_gemm_sm8_pack_weights(
            args.q_sm8.as_ptr() as *const u8,
            args.scales_bf16.as_ptr(),
            args.out_weight_packed.as_mut_ptr(),
            args.out_scales_packed.as_mut_ptr(),
            args.n,
            args.k,
            args.num_groups,
            stream,
        )
    })?;
    Ok(())
}

/// One-shot GPU quantizer + packer: row-major `[n, k]` FP16 -> SM8 packed INT8 + FP16 scales.
#[inline]
pub fn gemm_sm8_quant_pack_fp16(
    weight_fp16: DevicePtr,
    out_weight_packed: DeviceMutPtr,
    out_scales_packed: DeviceMutPtr,
    n: i32,
    k: i32,
    group_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_gemm_sm8_quant_pack_fp16(
            weight_fp16.as_ptr(),
            out_weight_packed.as_mut_ptr(),
            out_scales_packed.as_mut_ptr(),
            n,
            k,
            group_size,
            stream,
        )
    })?;
    Ok(())
}
