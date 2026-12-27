// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Bounded per-sequence Sliding-Window Attention (SWA-2048) modulo-ring KV manager
// for Muse-Glimmer 1.5 (39 main SWA-2048 layers + optional 5 DFlash-2 SWA-2048 layers) with exact
// RadixCache prefix tail snapshot save/restore and generation-guarded deferred DFlash-2 flush.
//
// Strictly zero `unsafe`, zero production `.unwrap()/.expect()`.

use std::collections::VecDeque;

use anyhow::{Result, bail};
use r80_ops::mem as ops_mem;
use r80_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use r80_plan::MuseGlimmerSwaLayout;

use crate::blocks::PagedKvArena;
use crate::blocks::dflash2::df_kv_buffer_layout;
use crate::{MtpRoundInput, StepInput};

#[cfg(test)]
use super::swa_prefix::{live_tail_block_range, ring_tail_runs};

/// Manages bounded modulo-ring SWA KV storage for Muse-Glimmer's 39 main SWA-2048 layers and
/// (when DFlash-2 carries `sliding_window > 0`) its 5 DFlash-2 SWA-2048 layers, plus exact
/// RadixCache prefix tail snapshot pools.
pub(super) struct MuseGlimmerSwaManager {
    pub(super) arena: PagedKvArena,
    pub(super) prefix_arena: Option<PagedKvArena>,
    pub(super) df_prefix_k: Vec<DeviceBuffer>,
    pub(super) df_prefix_v: Vec<DeviceBuffer>,
    pub(super) df_prefix_scale_off: usize,
    pub(super) df_data_bpb: usize,
    pub(super) df_scale_bpb: usize,

    pub(super) main_ring_blocks: usize,
    pub(super) df_ring_blocks: usize,
    pub(super) tail_blocks: usize,
    pub(super) df_tail_blocks: usize,
    pub(super) swa_window: usize,
    pub(super) df_swa_window: usize,
    pub(super) block_size: usize,
    pub(super) num_active_rings: usize,
    pub(super) dummy_ring: usize,
    pub(super) dummy_state_slot: i32,
    pub(super) prefix_slot_start: i32,
    pub(super) num_prefix_slots: usize,

    pub(super) prefix_seq_len: Vec<usize>,
    pub(super) prefix_gen: Vec<u64>,
    pub(super) prefix_valid: Vec<bool>,
    /// Deferred `(src_active, src_gen, dst_prefix, dst_pgen)` flushed right after `dflash2.prefill_sync`.
    pub(super) pending_df_prefix_saves: Vec<(i32, u64, i32, u64)>,

    pub(super) slot_to_ring: Vec<Option<usize>>,
    pub(super) slot_seq_len: Vec<usize>,
    pub(super) slot_gen: Vec<u64>,
    next_gen: u64,
    free_rings: VecDeque<usize>,

    max_batch: usize,
    max_step_tokens: usize,
    max_blocks_per_seq_cap: usize,

    d_block_table: DeviceBuffer,
    d_slot_mapping: DeviceBuffer,
    h_block_table: Vec<i32>,
    h_slot_mapping: Vec<i32>,
    last_bt_stride: usize,
    last_row_ring: Vec<Option<usize>>,

    df_d_block_table: DeviceBuffer,
    df_d_slot_mapping: DeviceBuffer,
    df_h_block_table: Vec<i32>,
    df_h_slot_mapping: Vec<i32>,
    df_last_bt_stride: usize,
    df_last_row_ring: Vec<Option<usize>>,

    /// Last speculative verify round `(old_state_slot, base_kv_len, candidate_out_state_slots)`
    /// for O(1) ring handoff and exact committed `slot_seq_len` reconciliation.
    last_mtp_slots: Vec<(i32, usize, Vec<i32>)>,
}

impl MuseGlimmerSwaManager {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc(
        sess: &Session,
        layout: &MuseGlimmerSwaLayout,
        total_state_slots: usize,
        dummy_state_slot: i32,
        prefix_slot_start: i32,
        max_batch: usize,
        max_step_tokens: usize,
        max_blocks_per_seq_cap: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let dummy_ring = layout.num_active_rings;
        let arena = PagedKvArena::alloc(
            sess,
            layout.swa_main_layers,
            layout.main_swa_ring_total_blocks,
            layout.block_size,
            layout.local_kv_heads,
            layout.head_dim,
            layout.kv_codec,
            stream,
        )?;
        let prefix_arena = if layout.num_prefix_slots > 0 && layout.tail_blocks > 0 {
            Some(PagedKvArena::alloc(
                sess,
                layout.swa_main_layers,
                layout.main_swa_prefix_total_blocks,
                layout.block_size,
                layout.local_kv_heads,
                layout.head_dim,
                layout.kv_codec,
                stream,
            )?)
        } else {
            None
        };

        let mut df_prefix_k = Vec::new();
        let mut df_prefix_v = Vec::new();
        let mut df_prefix_scale_off = 0usize;
        let mut df_data_bpb = 0usize;
        let mut df_scale_bpb = 0usize;
        if layout.df_swa_layers > 0 {
            df_data_bpb = (layout.block_size
                * layout.df_local_kv_heads
                * layout.df_head_dim
                * layout.kv_codec.bytes_per_elem_x2())
                / 2;
            df_scale_bpb = if layout.kv_codec.has_scales() {
                layout.block_size * layout.df_local_kv_heads * std::mem::size_of::<f32>()
            } else {
                0
            };
            if layout.num_prefix_slots > 0 && layout.df_tail_blocks > 0 {
                let (pfx_bytes, pfx_soff, _) = df_kv_buffer_layout(
                    layout.df_swa_prefix_total_blocks,
                    layout.block_size,
                    layout.df_local_kv_heads,
                    layout.df_head_dim,
                    layout.kv_codec,
                );
                df_prefix_scale_off = pfx_soff;
                df_prefix_k.reserve(layout.df_swa_layers);
                df_prefix_v.reserve(layout.df_swa_layers);
                for _ in 0..layout.df_swa_layers {
                    df_prefix_k.push(sess.alloc_zeroed(pfx_bytes, stream)?);
                    df_prefix_v.push(sess.alloc_zeroed(pfx_bytes, stream)?);
                }
            }
        }

        let mut free_rings = VecDeque::with_capacity(layout.num_active_rings);
        for r in 0..layout.num_active_rings {
            free_rings.push_back(r);
        }
        let mb = max_batch.max(1);
        let tok_elems = max_step_tokens.max(1);
        let cap = max_blocks_per_seq_cap.max(1);
        let bt_elems = mb * cap;
        let d_block_table = sess.alloc_zeroed(bt_elems * 4, stream)?;
        let d_slot_mapping = sess.alloc_zeroed(tok_elems * 4, stream)?;

        let has_df = layout.df_swa_layers > 0 && layout.df_ring_blocks > 0;
        let df_bt_elems = if has_df { bt_elems } else { 0 };
        let df_tok_elems = if has_df { tok_elems } else { 0 };
        let df_d_block_table = sess.alloc_zeroed(df_bt_elems * 4, stream)?;
        let df_d_slot_mapping = sess.alloc_zeroed(df_tok_elems * 4, stream)?;

        Ok(Self {
            arena,
            prefix_arena,
            df_prefix_k,
            df_prefix_v,
            df_prefix_scale_off,
            df_data_bpb,
            df_scale_bpb,
            main_ring_blocks: layout.main_ring_blocks,
            df_ring_blocks: layout.df_ring_blocks,
            tail_blocks: layout.tail_blocks,
            df_tail_blocks: layout.df_tail_blocks,
            swa_window: layout.swa_window,
            df_swa_window: layout.df_swa_window,
            block_size: layout.block_size,
            num_active_rings: layout.num_active_rings,
            dummy_ring,
            dummy_state_slot,
            prefix_slot_start,
            num_prefix_slots: layout.num_prefix_slots,
            prefix_seq_len: vec![0; layout.num_prefix_slots.max(1)],
            prefix_gen: vec![0; layout.num_prefix_slots.max(1)],
            prefix_valid: vec![false; layout.num_prefix_slots.max(1)],
            pending_df_prefix_saves: Vec::new(),
            slot_to_ring: vec![None; total_state_slots.max(1)],
            slot_seq_len: vec![0; total_state_slots.max(1)],
            slot_gen: vec![0; total_state_slots.max(1)],
            next_gen: 1,
            free_rings,
            max_batch: mb,
            max_step_tokens: tok_elems,
            max_blocks_per_seq_cap: cap,
            d_block_table,
            d_slot_mapping,
            h_block_table: vec![0i32; bt_elems],
            h_slot_mapping: vec![0i32; tok_elems],
            last_bt_stride: 0,
            last_row_ring: vec![None; mb],
            df_d_block_table,
            df_d_slot_mapping,
            df_h_block_table: vec![0i32; df_bt_elems],
            df_h_slot_mapping: vec![-1i32; df_tok_elems],
            df_last_bt_stride: 0,
            df_last_row_ring: vec![None; mb],
            last_mtp_slots: Vec::new(),
        })
    }

    #[inline]
    pub(super) fn has_df_swa(&self) -> bool {
        self.df_ring_blocks > 0
    }

    #[inline]
    pub(super) fn df_dummy_block(&self) -> i32 {
        (self.dummy_ring * self.df_ring_blocks) as i32
    }

    #[inline]
    pub(super) fn d_block_table_dev_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_block_table)
    }

    #[inline]
    pub(super) fn d_slot_mapping_dev_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_slot_mapping)
    }

    #[inline]
    pub(super) fn df_d_block_table_ref(&self) -> &DeviceBuffer {
        &self.df_d_block_table
    }

    #[inline]
    pub(super) fn df_d_slot_mapping_dev_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.df_d_slot_mapping)
    }

    #[inline]
    pub(super) fn bump_gen(&mut self) -> u64 {
        let g = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        g
    }

    pub(super) fn bind_slot(&mut self, state_slot: i32) -> Result<usize> {
        if state_slot < 0 || state_slot == self.dummy_state_slot {
            return Ok(self.dummy_ring);
        }
        let idx = state_slot as usize;
        if idx >= self.slot_to_ring.len() {
            bail!(
                "MuseGlimmerSwaManager::bind_slot out of range: slot={state_slot}, cap={}",
                self.slot_to_ring.len()
            );
        }
        if let Some(ring) = self.slot_to_ring[idx] {
            return Ok(ring);
        }
        let ring = self.free_rings.pop_front().ok_or_else(|| {
            anyhow::anyhow!(
                "MuseGlimmerSwaManager exhausted all {} active rings (slot={state_slot})",
                self.num_active_rings
            )
        })?;
        self.slot_to_ring[idx] = Some(ring);
        Ok(ring)
    }

    pub(super) fn reset_slots(&mut self, slots: &[i32]) {
        for &s in slots {
            if s >= 0 && s != self.dummy_state_slot {
                let idx = s as usize;
                if idx < self.slot_seq_len.len() {
                    self.slot_seq_len[idx] = 0;
                    self.slot_gen[idx] = self.bump_gen();
                }
            }
        }
    }

    pub(super) fn release_slots(&mut self, slots: &[i32]) {
        for row in 0..self.last_mtp_slots.len() {
            let (old, _, candidates) = &mut self.last_mtp_slots[row];
            if slots.iter().any(|&s| {
                s >= 0 && s != self.dummy_state_slot && (s == *old || candidates.contains(&s))
            }) {
                let owner = std::mem::replace(old, self.dummy_state_slot);
                candidates.clear();
                if !slots.contains(&owner) {
                    self.release_slot(owner);
                }
            }
        }
        for &s in slots {
            self.release_slot(s);
        }
    }

    fn release_slot(&mut self, s: i32) {
        if s < 0 || s == self.dummy_state_slot || s as usize >= self.slot_to_ring.len() {
            return;
        }
        let idx = s as usize;
        self.slot_gen[idx] = self.bump_gen();
        self.slot_seq_len[idx] = 0;
        if let Some(ring) = self.slot_to_ring[idx].take() {
            self.free_rings.push_back(ring);
            for cached in &mut self.last_row_ring {
                if *cached == Some(ring) {
                    *cached = None;
                }
            }
            for cached in &mut self.df_last_row_ring {
                if *cached == Some(ring) {
                    *cached = None;
                }
            }
        }
    }

    pub(super) fn migrate_slot(&mut self, old_slot: i32, new_slot: i32) {
        if old_slot == new_slot || old_slot < 0 || old_slot == self.dummy_state_slot {
            return;
        }
        let old_idx = old_slot as usize;
        if old_idx >= self.slot_to_ring.len() {
            return;
        }
        let Some(ring) = self.slot_to_ring[old_idx].take() else {
            return;
        };
        let seq_len = self.slot_seq_len[old_idx];
        self.slot_seq_len[old_idx] = 0;
        self.slot_gen[old_idx] = self.bump_gen();
        if new_slot >= 0
            && new_slot != self.dummy_state_slot
            && (new_slot as usize) < self.slot_to_ring.len()
        {
            let new_idx = new_slot as usize;
            if let Some(prev) = self.slot_to_ring[new_idx].replace(ring) {
                self.free_rings.push_back(prev);
            }
            self.slot_seq_len[new_idx] = seq_len;
            self.slot_gen[new_idx] = self.bump_gen();
        } else {
            self.free_rings.push_back(ring);
        }
    }

    #[inline]
    pub(super) fn main_phys_slot(&self, ring: usize, pos: i32) -> i32 {
        let p = pos.max(0) as usize;
        let lb = p / self.block_size;
        let off = p % self.block_size;
        let phys_blk = ring * self.main_ring_blocks + (lb % self.main_ring_blocks);
        (phys_blk * self.block_size + off) as i32
    }

    #[inline]
    pub(super) fn df_phys_slot(&self, ring: usize, pos: i32) -> i32 {
        let p = pos.max(0) as usize;
        let lb = p / self.block_size;
        let off = p % self.block_size;
        let phys_blk = ring * self.df_ring_blocks + (lb % self.df_ring_blocks);
        (phys_blk * self.block_size + off) as i32
    }

    fn upload_main_bt_row(
        &mut self,
        row: usize,
        ring: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let base = (ring * self.main_ring_blocks) as i32;
        let r = self.main_ring_blocks;
        let start = row * stride;
        let row_slice = &mut self.h_block_table[start..start + stride];
        for (lb, dst) in row_slice.iter_mut().enumerate() {
            *dst = base + (lb % r) as i32;
        }
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&self.d_block_table, start * 4),
            &self.h_block_table[start..start + stride],
            stream,
        )?;
        self.last_row_ring[row] = Some(ring);
        Ok(())
    }

    fn upload_df_bt_row(
        &mut self,
        row: usize,
        ring: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let base = (ring * self.df_ring_blocks) as i32;
        let r = self.df_ring_blocks;
        let start = row * stride;
        let row_slice = &mut self.df_h_block_table[start..start + stride];
        for (lb, dst) in row_slice.iter_mut().enumerate() {
            *dst = base + (lb % r) as i32;
        }
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&self.df_d_block_table, start * 4),
            &self.df_h_block_table[start..start + stride],
            stream,
        )?;
        self.df_last_row_ring[row] = Some(ring);
        Ok(())
    }

    /// Stages main SWA `block_table`/`slot_mapping` and DFlash-2 SWA prefill `slot_mapping`
    /// (writing only the tail `min(q_len, df_swa_window)` tokens per sequence to DFlash-2's ring).
    pub(super) fn stage_step(&mut self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        let num_seqs = input.num_seqs.max(0) as usize;
        let num_tokens = input.num_tokens.max(0) as usize;
        let stride = input.max_blocks_per_seq.max(1) as usize;
        if num_seqs > self.max_batch || num_tokens > self.max_step_tokens {
            bail!(
                "MuseGlimmerSwaManager::stage_step bounds exceeded: seqs={num_seqs}/{}, tok={num_tokens}/{}",
                self.max_batch,
                self.max_step_tokens
            );
        }
        if stride > self.max_blocks_per_seq_cap {
            bail!(
                "MuseGlimmerSwaManager::stage_step stride={stride} > cap={}",
                self.max_blocks_per_seq_cap
            );
        }
        if self.last_bt_stride != stride {
            self.last_row_ring.fill(None);
            self.last_bt_stride = stride;
        }

        let has_df = self.has_df_swa();
        if has_df && num_tokens > 0 {
            self.df_h_slot_mapping[..num_tokens].fill(-1);
        }

        for s in 0..num_seqs {
            let slot = input
                .state_slots
                .get(s)
                .copied()
                .unwrap_or(self.dummy_state_slot);
            let ring = self.bind_slot(slot)?;
            if slot >= 0 && slot != self.dummy_state_slot {
                let kv_len = input.seq_lens.get(s).copied().unwrap_or(0).max(0) as usize;
                self.slot_seq_len[slot as usize] = kv_len;
            }
            if self.last_row_ring[s] != Some(ring) {
                self.upload_main_bt_row(s, ring, stride, stream)?;
            }
            let q0 = input.query_start_loc.get(s).copied().unwrap_or(0).max(0) as usize;
            let q1 = input
                .query_start_loc
                .get(s + 1)
                .copied()
                .unwrap_or(q0 as i32)
                .max(q0 as i32)
                .min(num_tokens as i32) as usize;
            for t in q0..q1 {
                let pos = input.positions.get(t).copied().unwrap_or(0);
                self.h_slot_mapping[t] = self.main_phys_slot(ring, pos);
            }
            if has_df {
                let q_len = q1.saturating_sub(q0);
                let keep = q_len.min(self.df_swa_window);
                let df_start = q1.saturating_sub(keep);
                for t in df_start..q1 {
                    let pos = input.positions.get(t).copied().unwrap_or(0);
                    self.df_h_slot_mapping[t] = self.df_phys_slot(ring, pos);
                }
            }
        }
        if num_tokens > 0 {
            self.d_slot_mapping
                .copy_from_host_slice(&self.h_slot_mapping[..num_tokens], stream)?;
            if has_df {
                self.df_d_slot_mapping
                    .copy_from_host_slice(&self.df_h_slot_mapping[..num_tokens], stream)?;
            }
        }
        Ok(())
    }

    pub(super) fn stage_graph_capture(
        &mut self,
        bucket_size: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.last_row_ring.fill(None);
        self.last_bt_stride = stride;
        let dummy_slot = self.main_phys_slot(self.dummy_ring, 0);
        for s in 0..bucket_size {
            self.upload_main_bt_row(s, self.dummy_ring, stride, stream)?;
            self.h_slot_mapping[s] = dummy_slot;
        }
        if bucket_size > 0 {
            self.d_slot_mapping
                .copy_from_host_slice(&self.h_slot_mapping[..bucket_size], stream)?;
        }
        Ok(())
    }

    pub(super) fn stage_graph_replay(
        &mut self,
        input: &StepInput,
        bucket_size: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.last_bt_stride != stride {
            self.last_row_ring.fill(None);
            self.last_bt_stride = stride;
        }
        let actual_b = input.num_seqs.max(0) as usize;
        let dummy_slot = self.main_phys_slot(self.dummy_ring, 0);
        for s in 0..bucket_size {
            let ring = if s < actual_b {
                let slot = input
                    .state_slots
                    .get(s)
                    .copied()
                    .unwrap_or(self.dummy_state_slot);
                let r = self.bind_slot(slot)?;
                if slot >= 0 && slot != self.dummy_state_slot {
                    let kv_len = input.seq_lens.get(s).copied().unwrap_or(0).max(0) as usize;
                    self.slot_seq_len[slot as usize] = kv_len;
                }
                let pos = input.positions.get(s).copied().unwrap_or(0);
                self.h_slot_mapping[s] = self.main_phys_slot(r, pos);
                r
            } else {
                self.h_slot_mapping[s] = dummy_slot;
                self.dummy_ring
            };
            if self.last_row_ring[s] != Some(ring) {
                self.upload_main_bt_row(s, ring, stride, stream)?;
            }
        }
        if bucket_size > 0 {
            self.d_slot_mapping
                .copy_from_host_slice(&self.h_slot_mapping[..bucket_size], stream)?;
        }
        Ok(())
    }

    pub(super) fn stage_main_verify_graph_capture(
        &mut self,
        bucket_size: usize,
        k1: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.last_row_ring.fill(None);
        self.last_bt_stride = stride;
        for s in 0..bucket_size {
            self.upload_main_bt_row(s, self.dummy_ring, stride, stream)?;
            for j in 0..k1 {
                self.h_slot_mapping[s * k1 + j] = self.main_phys_slot(self.dummy_ring, j as i32);
            }
        }
        let total = bucket_size * k1;
        if total > 0 {
            self.d_slot_mapping
                .copy_from_host_slice(&self.h_slot_mapping[..total], stream)?;
        }
        Ok(())
    }

    pub(super) fn stage_df_graph_capture(
        &mut self,
        bucket_size: usize,
        k1: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.has_df_swa() {
            return Ok(());
        }
        self.df_last_row_ring.fill(None);
        self.df_last_bt_stride = stride;
        for s in 0..bucket_size {
            self.upload_df_bt_row(s, self.dummy_ring, stride, stream)?;
            for j in 0..k1 {
                self.df_h_slot_mapping[s * k1 + j] = self.df_phys_slot(self.dummy_ring, j as i32);
            }
        }
        let total = bucket_size * k1;
        if total > 0 {
            self.df_d_slot_mapping
                .copy_from_host_slice(&self.df_h_slot_mapping[..total], stream)?;
        }
        Ok(())
    }

    /// Stages both main SWA and (when active) DFlash-2 SWA `block_table` + `slot_mapping` for a
    /// DFlash-2 draft+verify+sync round, returning the `eff_b * k1` DFlash-2 slot mapping slice.
    pub(super) fn stage_mtp_verify(
        &mut self,
        round: &MtpRoundInput,
        eff_b: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<Option<Vec<i32>>> {
        let actual_b = round.num_seqs.max(0) as usize;
        let k1 = round.mtp_steps.max(0) as usize + 1;
        let total_toks = eff_b * k1;
        if eff_b > self.max_batch || total_toks > self.max_step_tokens {
            bail!(
                "MuseGlimmerSwaManager::stage_mtp_verify bounds exceeded: b={eff_b}/{}, tok={total_toks}/{}",
                self.max_batch,
                self.max_step_tokens
            );
        }
        if stride > self.max_blocks_per_seq_cap {
            bail!(
                "MuseGlimmerSwaManager::stage_mtp_verify stride={stride} > cap={}",
                self.max_blocks_per_seq_cap
            );
        }
        if self.last_bt_stride != stride {
            self.last_row_ring.fill(None);
            self.last_bt_stride = stride;
        }
        let has_df = self.has_df_swa();
        if has_df && self.df_last_bt_stride != stride {
            self.df_last_row_ring.fill(None);
            self.df_last_bt_stride = stride;
        }
        self.last_mtp_slots.clear();
        let mut df_slots_out = if has_df {
            vec![0i32; total_toks]
        } else {
            Vec::new()
        };

        for s in 0..eff_b {
            let ring = if s < actual_b {
                let slot = round
                    .state_slots
                    .get(s)
                    .copied()
                    .unwrap_or(self.dummy_state_slot);
                let r = self.bind_slot(slot)?;
                let base = round.base_kv_lens.get(s).copied().unwrap_or(0);
                if slot >= 0 && slot != self.dummy_state_slot {
                    self.slot_seq_len[slot as usize] = (base + k1 as i32).max(0) as usize;
                }
                let cand_start = s * k1;
                let cand_end = ((s + 1) * k1).min(round.out_state_slots.len());
                let cands = if cand_start < cand_end {
                    round.out_state_slots[cand_start..cand_end].to_vec()
                } else {
                    Vec::new()
                };
                self.last_mtp_slots
                    .push((slot, base.max(0) as usize, cands));
                for j in 0..k1 {
                    let pos = base + j as i32;
                    self.h_slot_mapping[s * k1 + j] = self.main_phys_slot(r, pos);
                    if has_df {
                        let ds = self.df_phys_slot(r, pos);
                        self.df_h_slot_mapping[s * k1 + j] = ds;
                        df_slots_out[s * k1 + j] = ds;
                    }
                }
                r
            } else {
                for j in 0..k1 {
                    self.h_slot_mapping[s * k1 + j] =
                        self.main_phys_slot(self.dummy_ring, j as i32);
                    if has_df {
                        let ds = self.df_phys_slot(self.dummy_ring, j as i32);
                        self.df_h_slot_mapping[s * k1 + j] = ds;
                        df_slots_out[s * k1 + j] = ds;
                    }
                }
                self.dummy_ring
            };
            if self.last_row_ring[s] != Some(ring) {
                self.upload_main_bt_row(s, ring, stride, stream)?;
            }
            if has_df && self.df_last_row_ring[s] != Some(ring) {
                self.upload_df_bt_row(s, ring, stride, stream)?;
            }
        }
        if total_toks > 0 {
            self.d_slot_mapping
                .copy_from_host_slice(&self.h_slot_mapping[..total_toks], stream)?;
            if has_df {
                self.df_d_slot_mapping
                    .copy_from_host_slice(&self.df_h_slot_mapping[..total_toks], stream)?;
            }
        }
        Ok(if has_df { Some(df_slots_out) } else { None })
    }

    pub(super) fn commit_mtp_sync(&mut self, accept_indices: &[i32]) {
        let saved = std::mem::take(&mut self.last_mtp_slots);
        for (s, (old_slot, base_kv_len, cands)) in saved.into_iter().enumerate() {
            let acc = accept_indices.get(s).copied().unwrap_or(0).max(0) as usize;
            let committed_len = base_kv_len + acc + 1;
            let target_slot = if let Some(&chosen) = cands.get(acc) {
                self.migrate_slot(old_slot, chosen);
                chosen
            } else {
                old_slot
            };
            if target_slot >= 0
                && target_slot != self.dummy_state_slot
                && (target_slot as usize) < self.slot_seq_len.len()
            {
                self.slot_seq_len[target_slot as usize] = committed_len;
            }
        }
    }
}

#[cfg(test)]
#[path = "swa_tests.rs"]
mod tests;
