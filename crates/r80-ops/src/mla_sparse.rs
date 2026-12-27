// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Safe wrappers for the sparse MLA over 4-bit context rows and the operators around it.

use anyhow::Result;
use r80_sys::ffi::{
    OnecatHeadLinearDesc, OnecatHeadLinearPackDesc, OnecatKvBlockCopyManyDesc,
    OnecatMlaSparseInt4Desc, OnecatMlaSparseRowBank, OnecatMlaSparseRowCopyDesc,
    OnecatMlaSparseRowFetchDesc, OnecatMlaSparseRowListDesc, OnecatMlaSparseRowWriteDesc,
    OnecatMlaSparseTiers, OnecatResidualGateDesc, OnecatRopeAnglesDesc, OnecatRotaryIndexPrepDesc,
    OnecatStream,
};
use r80_sys::{check, ffi};

#[inline]
pub fn rope_angles_fp32(desc: &OnecatRopeAnglesDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_rope_angles_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn head_linear_int8(desc: &OnecatHeadLinearDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_head_linear_int8(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn head_linear_pack_int8(desc: &OnecatHeadLinearPackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_head_linear_pack_int8(desc, stream) })?;
    Ok(())
}

fn raw(tiers: Option<&OnecatMlaSparseTiers>) -> *const OnecatMlaSparseTiers {
    tiers.map_or(std::ptr::null(), std::ptr::from_ref)
}

/// `tiers` says which rows of the pages lie in CPU RAM. Without it all are on the card.
#[inline]
pub fn attn_mla_sparse_row_write_int4(
    desc: &OnecatMlaSparseRowWriteDesc,
    tiers: Option<&OnecatMlaSparseTiers>,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatMlaSparseRowWriteDesc {
        tiers: raw(tiers),
        ..*desc
    };
    check(unsafe { ffi::onecat_attn_mla_sparse_row_write_int4(&desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_sparse_row_copy_int4(
    desc: &OnecatMlaSparseRowCopyDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_sparse_row_copy_int4(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_sparse_row_list(
    desc: &OnecatMlaSparseRowListDesc,
    tiers: Option<&OnecatMlaSparseTiers>,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatMlaSparseRowListDesc {
        tiers: raw(tiers),
        ..*desc
    };
    check(unsafe { ffi::onecat_attn_mla_sparse_row_list(&desc, stream) })?;
    Ok(())
}

/// Copies the rows that the last lists missed in the cache from CPU RAM, in all `banks` of the group.
#[inline]
pub fn attn_mla_sparse_row_fetch_int4(
    banks: &[OnecatMlaSparseRowBank],
    tiers: &OnecatMlaSparseTiers,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatMlaSparseRowFetchDesc {
        banks: banks.as_ptr(),
        tiers,
        num_banks: i32::try_from(banks.len())?,
        ..Default::default()
    };
    check(unsafe { ffi::onecat_attn_mla_sparse_row_fetch_int4(&desc, stream) })?;
    Ok(())
}

/// Copies blocks in all `desc.arrays` with one launch. With a cache for rows in CPU RAM, the rows of the targets lose
/// their places in it.
#[inline]
pub fn kv_block_copy_many(
    desc: &OnecatKvBlockCopyManyDesc,
    tiers: Option<&OnecatMlaSparseTiers>,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatKvBlockCopyManyDesc {
        tiers: raw(tiers),
        ..*desc
    };
    check(unsafe { ffi::onecat_kv_block_copy_many(&desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_rotary_index_prep_int8(
    desc: &OnecatRotaryIndexPrepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_rotary_index_prep_int8(desc, stream) })?;
    Ok(())
}

/// Heads that one launch of the attention takes on this library's cards.
#[inline]
pub fn attn_mla_sparse_int4_max_heads() -> i32 {
    unsafe { ffi::onecat_attn_mla_sparse_int4_max_heads() }
}

#[inline]
pub fn attn_mla_sparse_int4_workspace_bytes(
    num_tokens: i32,
    num_heads: i32,
    list_stride: i32,
) -> Result<usize> {
    let mut out_bytes = 0usize;
    check(unsafe {
        ffi::onecat_attn_mla_sparse_int4_workspace_bytes(
            num_tokens,
            num_heads,
            list_stride,
            &mut out_bytes,
        )
    })?;
    Ok(out_bytes)
}

#[inline]
pub fn attn_mla_sparse_int4(desc: &OnecatMlaSparseInt4Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_sparse_int4(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn residual_gate_fp16(desc: &OnecatResidualGateDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_residual_gate_fp16(desc, stream) })?;
    Ok(())
}
