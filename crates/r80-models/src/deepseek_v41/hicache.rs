// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — What DeepSeek-V4.1 keeps in CPU RAM to resume a prompt later.
//
// Per context block: the compressed INT8 keys/values and index keys of every cache group with
// their scales. Per snapshot: the last 144 positions of every layer's window and the half-filled
// pairs of the ratio-2 compressors, the same buffers `copy_prefix_state_slots` moves between slots
// on the card. Two more things belong to a sequence but not to a snapshot:
//   - the drafter's context rings start empty after any restore,
//   - the Engram reader takes the three words before a chunk from the prompt itself.

use anyhow::Result;
use r80_ops::mem as ops_mem;
use r80_ops::{Event, HostMutPtr, HostPtr, OnecatStream};

use super::DeepseekV41Rank;
use super::types::DSV41_WIN_RING_LEN;
use crate::blocks::host_slab::{HostTierView, RecordRow, load_packed, record_bytes, save_packed};

/// Bytes per context block in the four buffers of a cache group that keeps `rows` rows per block:
/// keys/values, their scales, index keys, their scales.
#[inline]
const fn block_record_bytes(rows: usize) -> [usize; 4] {
    [rows * 512, rows * 8 * 4, rows * 128, rows * 2 * 4]
}

const WINDOW_RECORD_BYTES: usize = (DSV41_WIN_RING_LEN as usize) * 512 * 2;
const PAIR_RECORD_BYTES: usize = 2 * 512 * 4;

impl DeepseekV41Rank {
    pub(crate) fn host_tier_view(&self) -> HostTierView {
        HostTierView {
            blocks: self.block_rows(),
            snapshots: self.snapshot_rows(),
            block_shards: (self.dcp_size.max(1), self.dcp_rank),
        }
    }

    fn block_rows(&self) -> Vec<RecordRow> {
        let mut rows = Vec::with_capacity(4 * self.comp_cache_ratios.len());
        for (group, &ratio) in self.comp_cache_ratios.iter().enumerate() {
            let sizes = block_record_bytes((self.block_size / ratio.max(1)) as usize);
            let buffers = [
                &self.comp_kv_i8[group],
                &self.comp_kv_scales[group],
                &self.k_idx_i8[group],
                &self.k_idx_scales[group],
            ];
            for (buffer, size) in buffers.into_iter().zip(sizes) {
                rows.push(RecordRow::new(buffer, size));
            }
        }
        rows
    }

    fn snapshot_rows(&self) -> Vec<RecordRow> {
        let windows = self
            .win_ring_caches
            .iter()
            .map(|b| (b, WINDOW_RECORD_BYTES));
        let pairs = self
            .c2_partial_states
            .iter()
            .map(|b| (b, PAIR_RECORD_BYTES));
        windows
            .chain(pairs)
            .map(|(buffer, size)| RecordRow::new(buffer, size))
            .collect()
    }

    /// Where this card keeps block `block`, if it is one of its own.
    fn own_block_record(&self, block: usize) -> Option<usize> {
        let cards = self.dcp_size.max(1);
        (block % cards == self.dcp_rank).then_some(block / cards)
    }

    pub(super) fn host_bytes_per_block(&self) -> usize {
        record_bytes(&self.block_rows())
    }

    pub(super) fn host_bytes_per_snapshot(&self) -> usize {
        record_bytes(&self.snapshot_rows())
    }

    pub(super) fn save_block(
        &self,
        block: usize,
        host: HostMutPtr,
        stream: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        let bytes = match self.own_block_record(block) {
            Some(record) => save_packed(&self.block_rows(), record, host, stream)?,
            None => 0,
        };
        ops_mem::event_record(done, stream)?;
        Ok(bytes)
    }

    pub(super) fn load_block(
        &self,
        host: HostPtr,
        block: usize,
        stream: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        let bytes = match self.own_block_record(block) {
            Some(record) => load_packed(&self.block_rows(), record, host, stream)?,
            None => 0,
        };
        ops_mem::event_record(done, stream)?;
        Ok(bytes)
    }

    pub(super) fn save_snapshot(
        &self,
        slot: usize,
        host: HostMutPtr,
        stream: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        let bytes = save_packed(&self.snapshot_rows(), slot, host, stream)?;
        ops_mem::event_record(done, stream)?;
        Ok(bytes)
    }

    pub(super) fn load_snapshot(
        &self,
        host: HostPtr,
        slot: usize,
        stream: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        let bytes = load_packed(&self.snapshot_rows(), slot, host, stream)?;
        ops_mem::event_record(done, stream)?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::super::types::{dsv41_compress_ratio, dsv41_is_kv_source};
    use super::{PAIR_RECORD_BYTES, WINDOW_RECORD_BYTES, block_record_bytes};

    #[test]
    fn a_block_of_the_40_layer_model_takes_27_200_bytes() {
        let bytes: usize = (0..40)
            .filter(|&layer| dsv41_is_kv_source(layer))
            .flat_map(|layer| block_record_bytes(16 / dsv41_compress_ratio(layer) as usize))
            .sum();
        assert_eq!(bytes, 27_200);
        assert_eq!(block_record_bytes(16).iter().sum::<usize>(), 16 * 680);
    }

    #[test]
    fn a_window_holds_144_positions_and_a_pair_two_rows() {
        assert_eq!(WINDOW_RECORD_BYTES, 144 * 1_024);
        assert_eq!(PAIR_RECORD_BYTES, 4_096);
    }
}
