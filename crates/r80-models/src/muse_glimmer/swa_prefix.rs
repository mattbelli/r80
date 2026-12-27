// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Prefix snapshot save/restore and D2D block-copy helpers for MuseGlimmerSwaManager.
//
// Strictly zero `unsafe`, zero production `.unwrap()/.expect()`.

use anyhow::{Result, bail};
use r80_ops::mem as ops_mem;
use r80_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream};

use crate::blocks::PagedKvArena;
use crate::blocks::dflash2::DFlash2Shared;

use super::swa::MuseGlimmerSwaManager;

/// Computes `(start_blk, count)` covering every live token in `[max(0, seq_len - window), seq_len)`.
#[inline]
pub(super) fn live_tail_block_range(
    seq_len: usize,
    window: usize,
    block_size: usize,
    max_tail_blocks: usize,
) -> Result<(usize, usize)> {
    if seq_len == 0 || block_size == 0 || max_tail_blocks == 0 {
        return Ok((0, 0));
    }
    let hi_blk = seq_len.div_ceil(block_size);
    let lo_tok = seq_len.saturating_sub(window);
    let lo_blk = lo_tok / block_size;
    let needed = hi_blk.saturating_sub(lo_blk);
    if needed > max_tail_blocks {
        bail!(
            "MuseGlimmerSwaManager::live_tail_block_range: undersized tail arena (needed={needed} > max_tail_blocks={max_tail_blocks}, seq_len={seq_len}, window={window}, block_size={block_size})"
        );
    }
    Ok((hi_blk.saturating_sub(needed), needed))
}

/// Splits `[start_blk .. start_blk + count)` into at most 2 contiguous physical ring runs:
/// `[(ring_phys_start, snap_blk_offset, len); 2]`.
#[inline]
pub(super) fn ring_tail_runs(
    ring_base: usize,
    ring_blocks: usize,
    start_blk: usize,
    count: usize,
) -> [(usize, usize, usize); 2] {
    if count == 0 || ring_blocks == 0 {
        return [(0, 0, 0), (0, 0, 0)];
    }
    let ring_off = start_blk % ring_blocks;
    let first = count.min(ring_blocks - ring_off);
    let second = count - first;
    [(ring_base + ring_off, 0, first), (ring_base, first, second)]
}

fn copy_paged_blocks_d2d(
    src: &PagedKvArena,
    src_blk: usize,
    dst: &PagedKvArena,
    dst_blk: usize,
    num_blks: usize,
    stream: OnecatStream,
) -> Result<()> {
    if num_blks == 0 {
        return Ok(());
    }
    let data_bytes = num_blks * src.data_bytes_per_block;
    let scale_bytes = num_blks * src.scale_bytes_per_block;
    let src_data_off = src_blk * src.data_bytes_per_block;
    let dst_data_off = dst_blk * dst.data_bytes_per_block;
    let src_scale_off = src_blk * src.scale_bytes_per_block;
    let dst_scale_off = dst_blk * dst.scale_bytes_per_block;
    for (sl, dl) in src.layers.iter().zip(dst.layers.iter()) {
        if data_bytes > 0 {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dl.k_cache, dst_data_off),
                DevicePtr::from_buf_offset(&sl.k_cache, src_data_off),
                data_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dl.v_cache, dst_data_off),
                DevicePtr::from_buf_offset(&sl.v_cache, src_data_off),
                data_bytes,
                stream,
            )?;
        }
        if scale_bytes > 0
            && let (Some(sk), Some(dk)) = (sl.k_scales.as_ref(), dl.k_scales.as_ref())
        {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dk, dst_scale_off),
                DevicePtr::from_buf_offset(sk, src_scale_off),
                scale_bytes,
                stream,
            )?;
        }
        if scale_bytes > 0
            && let (Some(sv), Some(dv)) = (sl.v_scales.as_ref(), dl.v_scales.as_ref())
        {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dv, dst_scale_off),
                DevicePtr::from_buf_offset(sv, src_scale_off),
                scale_bytes,
                stream,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_df_blocks_d2d(
    src_k: &[DeviceBuffer],
    src_v: &[DeviceBuffer],
    src_scale_off: usize,
    src_blk: usize,
    dst_k: &[DeviceBuffer],
    dst_v: &[DeviceBuffer],
    dst_scale_off: usize,
    dst_blk: usize,
    num_blks: usize,
    data_bpb: usize,
    scale_bpb: usize,
    stream: OnecatStream,
) -> Result<()> {
    if num_blks == 0 {
        return Ok(());
    }
    let data_bytes = num_blks * data_bpb;
    let scale_bytes = num_blks * scale_bpb;
    let src_doff = src_blk * data_bpb;
    let dst_doff = dst_blk * data_bpb;
    let src_soff = src_scale_off + src_blk * scale_bpb;
    let dst_soff = dst_scale_off + dst_blk * scale_bpb;
    for ((sk, sv), (dk, dv)) in src_k
        .iter()
        .zip(src_v.iter())
        .zip(dst_k.iter().zip(dst_v.iter()))
    {
        if data_bytes > 0 {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dk, dst_doff),
                DevicePtr::from_buf_offset(sk, src_doff),
                data_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dv, dst_doff),
                DevicePtr::from_buf_offset(sv, src_doff),
                data_bytes,
                stream,
            )?;
        }
        if scale_bytes > 0 {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dk, dst_soff),
                DevicePtr::from_buf_offset(sk, src_soff),
                scale_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dv, dst_soff),
                DevicePtr::from_buf_offset(sv, src_soff),
                scale_bytes,
                stream,
            )?;
        }
    }
    Ok(())
}

impl MuseGlimmerSwaManager {
    #[inline]
    fn prefix_slot_index(&self, slot: i32) -> Option<usize> {
        if self.num_prefix_slots == 0 || slot < self.prefix_slot_start {
            return None;
        }
        let idx = (slot - self.prefix_slot_start) as usize;
        (idx < self.num_prefix_slots).then_some(idx)
    }

    /// Saves the exact live SWA tail covering `[seq_len - W, seq_len)` from active rings into
    /// prefix snapshot slots. When `defer_df` is true (standard prefill step where `mtp_prefill_sync`
    /// runs after `save_gdn_states`), DFlash-2 tail copy is deferred to `flush_df_prefix_saves`.
    pub(super) fn save_prefix_tails(
        &mut self,
        copies: &[(i32, i32)],
        df_shared: Option<&DFlash2Shared>,
        defer_df: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.prefix_arena.is_none() {
            return Ok(());
        }
        let has_df_pfx = !self.df_prefix_k.is_empty() && df_shared.is_some();
        for &(src_active, dst_prefix) in copies {
            let Some(p_idx) = self.prefix_slot_index(dst_prefix) else {
                continue;
            };
            let pgen = self.bump_gen();
            self.prefix_gen[p_idx] = pgen;
            self.prefix_valid[p_idx] = false;
            if src_active < 0 || src_active == self.dummy_state_slot {
                continue;
            }
            let su = src_active as usize;
            let Some(src_ring) = self.slot_to_ring.get(su).copied().flatten() else {
                continue;
            };
            let seq_len = self.slot_seq_len.get(su).copied().unwrap_or(0);
            let src_gen = self.slot_gen.get(su).copied().unwrap_or(0);
            self.prefix_seq_len[p_idx] = seq_len;

            let (start_blk, count) =
                live_tail_block_range(seq_len, self.swa_window, self.block_size, self.tail_blocks)?;
            let dst_base = p_idx * self.tail_blocks;
            let runs = ring_tail_runs(
                src_ring * self.main_ring_blocks,
                self.main_ring_blocks,
                start_blk,
                count,
            );
            if let Some(ref prefix_arena) = self.prefix_arena {
                for (ring_phys, snap_off, len) in runs {
                    copy_paged_blocks_d2d(
                        &self.arena,
                        ring_phys,
                        prefix_arena,
                        dst_base + snap_off,
                        len,
                        stream,
                    )?;
                }
            }

            if has_df_pfx {
                if defer_df {
                    self.pending_df_prefix_saves
                        .push((src_active, src_gen, dst_prefix, pgen));
                } else if let Some(df) = df_shared {
                    self.copy_df_ring_to_prefix(df, src_ring, p_idx, seq_len, stream)?;
                    self.prefix_valid[p_idx] = true;
                }
            } else {
                self.prefix_valid[p_idx] = true;
            }
        }
        Ok(())
    }

    fn copy_df_ring_to_prefix(
        &self,
        df: &DFlash2Shared,
        src_ring: usize,
        p_idx: usize,
        seq_len: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (start_blk, count) = live_tail_block_range(
            seq_len,
            self.df_swa_window,
            self.block_size,
            self.df_tail_blocks,
        )?;
        let dst_base = p_idx * self.df_tail_blocks;
        let runs = ring_tail_runs(
            src_ring * self.df_ring_blocks,
            self.df_ring_blocks,
            start_blk,
            count,
        );
        for (ring_phys, snap_off, len) in runs {
            copy_df_blocks_d2d(
                &df.k_caches,
                &df.v_caches,
                df.df_scale_off,
                ring_phys,
                &self.df_prefix_k,
                &self.df_prefix_v,
                self.df_prefix_scale_off,
                dst_base + snap_off,
                len,
                self.df_data_bpb,
                self.df_scale_bpb,
                stream,
            )?;
        }
        Ok(())
    }

    /// Flushes deferred DFlash-2 SWA tail snapshots right after `dflash2.prefill_sync` commits.
    pub(super) fn flush_df_prefix_saves(
        &mut self,
        df: &DFlash2Shared,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.df_prefix_k.is_empty() || self.pending_df_prefix_saves.is_empty() {
            self.pending_df_prefix_saves.clear();
            return Ok(());
        }
        let pending = std::mem::take(&mut self.pending_df_prefix_saves);
        for (src_active, src_gen, dst_prefix, dst_pgen) in pending {
            let Some(p_idx) = self.prefix_slot_index(dst_prefix) else {
                continue;
            };
            if self.prefix_gen[p_idx] != dst_pgen {
                continue;
            }
            let su = src_active as usize;
            if self.slot_gen.get(su).copied() != Some(src_gen) {
                continue;
            }
            let Some(src_ring) = self.slot_to_ring.get(su).copied().flatten() else {
                continue;
            };
            let seq_len = self.prefix_seq_len[p_idx];
            self.copy_df_ring_to_prefix(df, src_ring, p_idx, seq_len, stream)?;
            self.prefix_valid[p_idx] = true;
        }
        Ok(())
    }

    pub(super) fn validate_prefix_restores(&self, copies: &[(i32, i32)]) -> Result<()> {
        if self.prefix_arena.is_none() {
            return Ok(());
        }
        for &(src_prefix, _) in copies {
            let Some(p_idx) = self.prefix_slot_index(src_prefix) else {
                continue;
            };
            if !self.prefix_valid[p_idx] {
                bail!(
                    "MuseGlimmerSwaManager::validate_prefix_restores: prefix slot {src_prefix} is not finalized (stale or aborted DFlash-2 save)"
                );
            }
        }
        Ok(())
    }

    /// Restores the saved live SWA tail from each `(src_prefix, dst_active)` snapshot into
    /// active rings for both the 39 main SWA layers and (when active) 5 DFlash-2 SWA layers.
    pub(super) fn restore_prefix_tails(
        &mut self,
        copies: &[(i32, i32)],
        df_shared: Option<&DFlash2Shared>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.prefix_arena.is_none() {
            return Ok(());
        }
        for &(src_prefix, dst_active) in copies {
            let Some(p_idx) = self.prefix_slot_index(src_prefix) else {
                continue;
            };
            if !self.prefix_valid[p_idx] {
                bail!(
                    "MuseGlimmerSwaManager::restore_prefix_tails: prefix slot {src_prefix} was not finalized"
                );
            }
            if dst_active < 0 || dst_active == self.dummy_state_slot {
                continue;
            }
            let dst_ring = self.bind_slot(dst_active)?;
            let seq_len = self.prefix_seq_len[p_idx];
            let du = dst_active as usize;
            if du < self.slot_seq_len.len() {
                self.slot_seq_len[du] = seq_len;
                self.slot_gen[du] = self.bump_gen();
            }

            let (start_blk, count) =
                live_tail_block_range(seq_len, self.swa_window, self.block_size, self.tail_blocks)?;
            let src_base = p_idx * self.tail_blocks;
            let runs = ring_tail_runs(
                dst_ring * self.main_ring_blocks,
                self.main_ring_blocks,
                start_blk,
                count,
            );
            if let Some(ref prefix_arena) = self.prefix_arena {
                for (ring_phys, snap_off, len) in runs {
                    copy_paged_blocks_d2d(
                        prefix_arena,
                        src_base + snap_off,
                        &self.arena,
                        ring_phys,
                        len,
                        stream,
                    )?;
                }
            }

            if !self.df_prefix_k.is_empty()
                && let Some(df) = df_shared
            {
                let (df_start, df_count) = live_tail_block_range(
                    seq_len,
                    self.df_swa_window,
                    self.block_size,
                    self.df_tail_blocks,
                )?;
                let df_src_base = p_idx * self.df_tail_blocks;
                let df_runs = ring_tail_runs(
                    dst_ring * self.df_ring_blocks,
                    self.df_ring_blocks,
                    df_start,
                    df_count,
                );
                for (ring_phys, snap_off, len) in df_runs {
                    copy_df_blocks_d2d(
                        &self.df_prefix_k,
                        &self.df_prefix_v,
                        self.df_prefix_scale_off,
                        df_src_base + snap_off,
                        &df.k_caches,
                        &df.v_caches,
                        df.df_scale_off,
                        ring_phys,
                        len,
                        self.df_data_bpb,
                        self.df_scale_bpb,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }
}
