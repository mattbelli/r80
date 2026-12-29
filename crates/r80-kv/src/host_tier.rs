// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — CPU RAM tier that stores context blocks and prefix snapshots apart.
//
// [`crate::L2HostHiCache`] ties a snapshot to its block: the snapshot can only move to RAM when
// the block does. That fits models with small snapshots. Where a snapshot is as large as the
// context of several thousand tokens, few fit on the cards, and they must be able to leave while
// their blocks stay. In this mode:
//   - a snapshot that loses its slot on the cards goes to RAM; its blocks stay until room is needed,
//   - a prompt can resume from a snapshot in RAM whether its blocks are on the cards, in RAM or both.
//
// Where the cards themselves keep the rows of the last blocks in CPU RAM, a step pays for every visit there. So these
// blocks are for what sequences at work need beyond the cards: prefixes that have been idle for a while leave them first.
// Until somebody needs such a block, it is lent to the tier, as one more place for what has left the cards.

use std::cmp::Reverse;
use std::time::Duration;

use crate::block_pool::PagedKvPool;
use crate::hicache::{
    HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCachePrefetchOp, L2HostHiCache, PrefixL2Match,
};
use crate::host_snapshots::HostSnapshotStore;
use crate::prefix_state::HybridStateKind;

/// Blocks that leave the cards at a time. Neighbours travel in one copy, so a run costs about as
/// many copies as a single block.
const EVICT_RUN_BLOCKS: usize = 64;

/// Blocks of context per snapshot in CPU RAM: prompts are saved about every 4,096 tokens.
const BLOCKS_PER_SNAPSHOT: usize = 256;

/// Room in CPU RAM, per card.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostTierSize {
    pub blocks: usize,
    pub block_bytes: usize,
    pub snapshots: usize,
    pub snapshot_bytes: usize,
}

impl HostTierSize {
    /// Splits `bytes` so that every few thousand tokens of context have room for a snapshot. A
    /// stage of a pipeline whose snapshots are empty takes as many as the others want.
    pub fn split(bytes: usize, block_bytes: usize, snapshot_bytes: usize) -> Self {
        if block_bytes == 0 {
            return Self::default();
        }
        let snapshots = bytes / (BLOCKS_PER_SNAPSHOT * block_bytes + snapshot_bytes);
        let blocks = (bytes - snapshots * snapshot_bytes) / block_bytes;
        let size = Self {
            blocks,
            block_bytes,
            snapshots: if snapshot_bytes == 0 {
                blocks
            } else {
                snapshots
            },
            snapshot_bytes,
        };
        if size.blocks == 0 || size.snapshots == 0 {
            Self::default()
        } else {
            size
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.blocks == 0 || self.snapshots == 0
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.blocks * self.block_bytes + self.snapshots * self.snapshot_bytes
    }

    /// The room every card has.
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        Self {
            blocks: self.blocks.min(other.blocks),
            snapshots: self.snapshots.min(other.snapshots),
            ..self
        }
    }
}

impl PagedKvPool {
    /// Stores evicted blocks and snapshots in CPU RAM, apart from each other.
    pub fn enable_host_tier(&mut self, size: HostTierSize) {
        if size.is_empty() {
            return;
        }
        self.enable_hicache(size.blocks * size.block_bytes, size.block_bytes);
        self.host_snapshots = Some(HostSnapshotStore::new(size.snapshots));
    }

    /// Whether snapshots are stored apart from blocks ([`Self::enable_host_tier`]).
    #[inline]
    pub fn has_host_tier(&self) -> bool {
        self.host_snapshots.is_some()
    }

    /// Length in blocks of the longest prefix of `resident` that ends at a snapshot in CPU RAM that is `usable`, by
    /// the hash of its last block.
    pub fn deepest_host_snapshot(
        &self,
        resident: &PrefixL2Match,
        usable: impl Fn(u64) -> bool,
    ) -> Option<usize> {
        let total = resident.total_blocks();
        if let Some(ref snapshots) = self.host_snapshots {
            if snapshots.is_empty() {
                return None;
            }
            return (1..=total).rev().find(|&blocks| {
                let hash = resident.hashes[blocks - 1];
                snapshots.contains(hash) && usable(hash)
            });
        }
        let l2 = self.hicache.as_ref()?;
        (resident.l1_blocks + 1..=total).rev().find(|&blocks| {
            let hash = resident.hashes[blocks - 1];
            l2.has_gdn_snapshot(hash) && usable(hash)
        })
    }

    /// Protects a snapshot in RAM from being the next to make room.
    pub fn touch_host_snapshot(&mut self, block_hash: u64) {
        if let Some(ref mut snapshots) = self.host_snapshots {
            snapshots.touch(block_hash);
        }
    }

    /// Plans the copy of a snapshot from RAM into slot `card_slot` on the cards.
    pub fn plan_snapshot_restore(
        &mut self,
        block_hash: u64,
        card_slot: usize,
    ) -> Option<HiCachePrefetchOp> {
        let host_slot = self.host_snapshots.as_mut()?.start_restore(block_hash)?;
        Some(HiCachePrefetchOp {
            block_hash,
            l2_slot_id: HICACHE_SKIP_KV_EVICT_L1_BLOCK,
            dst_l1_block_id: HICACHE_SKIP_KV_EVICT_L1_BLOCK,
            dst_gdn_snapshot_slot: Some(card_slot),
            host_snapshot_slot: Some(host_slot),
        })
    }

    /// Plans the copy of the snapshot in `card_slot` to RAM. Returns whether RAM has it afterwards.
    pub(crate) fn store_host_snapshot(&mut self, block_hash: u64, card_slot: usize) -> bool {
        let Some(ref mut snapshots) = self.host_snapshots else {
            return false;
        };
        if let Some(host_slot) = snapshots.store(block_hash) {
            self.pending_evict_ops.push(HiCacheEvictOp {
                block_hash,
                l1_block_id: HICACHE_SKIP_KV_EVICT_L1_BLOCK,
                l2_slot_id: HICACHE_SKIP_KV_EVICT_L1_BLOCK,
                gdn_snapshot_slot: Some(card_slot),
                host_snapshot_slot: Some(host_slot),
            });
        }
        snapshots.contains(block_hash)
    }

    /// Sends a snapshot that lost its slot on the cards to RAM and leaves its blocks where they
    /// are. `false` when snapshots are not stored apart from blocks.
    pub(crate) fn move_snapshot_to_host(
        &mut self,
        block_hash: u64,
        state: &HybridStateKind,
    ) -> bool {
        let HybridStateKind::GdnSlot(card_slot) = *state else {
            return false;
        };
        if self.host_snapshots.is_none() || card_slot < 0 {
            return false;
        }
        let _ = self.radix.detach_state_anchor(block_hash);
        self.store_host_snapshot(block_hash, card_slot as usize);
        true
    }

    /// Blocks from number `count` on have no room on the cards. Prefixes that nobody has used for `idle_for` leave the
    /// cards before a sequence at work gets one of these. Said before any block is in use.
    pub fn set_blocks_on_card(&mut self, count: usize, idle_for: Duration) {
        (self.blocks_on_card, self.idle_for) = (count, idle_for);
        let mut free = Vec::with_capacity(self.free_unhashed_count);
        for shard in &mut self.free_unhashed_shards {
            free.extend(shard.drain());
        }
        self.free_unhashed_count = 0;
        free.into_iter().for_each(|Reverse(id)| self.put_back(id));
    }

    /// Nothing holds block `id` any more.
    pub(crate) fn put_back(&mut self, id: i32) {
        match self.borrower(id) {
            Some(tier) => tier.lend(id as usize),
            None => self.make_free(id),
        }
    }

    /// The RAM tier, if it may use block `id` while nobody else does.
    fn borrower(&mut self, id: i32) -> Option<&mut L2HostHiCache> {
        let lends = self.host_snapshots.is_some() && self.dcp_size == 1 && !self.is_on_card(id);
        self.hicache.as_mut().filter(|_| lends)
    }

    fn make_free(&mut self, id: i32) {
        self.free_unhashed_shards[(id as usize) % self.dcp_size].push(Reverse(id));
        self.free_unhashed_count += 1;
    }

    /// No block is free: some that are lent come back, or the least recently used prefix leaves.
    pub(crate) fn take_back_or_evict(&mut self) -> bool {
        loop {
            if let Some(ref mut tier) = self.hicache {
                let (back, moves) = tier.give_back(EVICT_RUN_BLOCKS);
                self.pending_evict_ops.extend(moves);
                back.iter().for_each(|&id| self.make_free(id as i32));
            }
            if self.free_unhashed_count > 0 {
                return true;
            }
            // What this frees may be lent at once, and then the next round takes it back.
            if self
                .evict_run_to_host(EVICT_RUN_BLOCKS, Duration::ZERO)
                .is_none()
            {
                return false;
            }
        }
    }

    /// A sequence at work is about to take `wanted` blocks.
    pub(crate) fn make_room_on_card(&mut self, wanted: usize) {
        if wanted == 0 || self.host_snapshots.is_none() || self.blocks_on_card >= self.num_blocks {
            return;
        }
        let mut missing = wanted - self.free_on_card(wanted);
        while missing > 0 && self.keeps_idle_on_card() {
            // What leaves the cards may take the place of something older in RAM. If there is no such place, it stays.
            let (tier, last_use) = (self.hicache.as_mut(), self.radix.next_to_go(self.idle_for));
            let run = tier.zip(last_use).map_or(0, |(tier, last_use)| {
                tier.room_for(EVICT_RUN_BLOCKS, last_use)
            });
            let Some(freed) = self.evict_run_to_host(run, self.idle_for) else {
                return;
            };
            missing = missing.saturating_sub(freed);
        }
    }

    /// How many blocks on the cards are free, up to `most`.
    pub(crate) fn free_on_card(&self, most: usize) -> usize {
        let free = self.free_unhashed_shards.iter().flatten();
        free.filter(|id| self.is_on_card(id.0)).take(most).count()
    }

    /// The block with the content of `hash`, if the RAM tier has it in one that is lent. A sequence that the cards have
    /// no room for keeps it where it is.
    pub(crate) fn take_over_lent(&mut self, hash: u64) -> Option<i32> {
        let id = self.hicache.as_mut()?.give_back_with(hash)?;
        self.blocks[id].ref_count = 1;
        Some(id as i32)
    }

    fn is_on_card(&self, id: i32) -> bool {
        usize::try_from(id).is_ok_and(|id| id < self.blocks_on_card)
    }

    fn keeps_idle_on_card(&self) -> bool {
        let on_card = &self.blocks[..self.blocks_on_card];
        on_card.iter().any(|b| b.in_radix && b.ref_count == 0)
    }

    /// Moves the least recently used blocks to RAM, at most `run` of them, if nobody has used them for `idle_for`. Returns
    /// how many blocks that frees on the cards, or `None` if nothing could go.
    pub(crate) fn evict_run_to_host(&mut self, run: usize, idle_for: Duration) -> Option<usize> {
        let evicted = self.radix.evict_idle_blocks(run, idle_for);
        if evicted.block_ids.is_empty() {
            return None;
        }
        let freed = evicted.block_ids.iter();
        let freed = freed.filter(|&&id| self.is_on_card(id)).count();
        // Evicted blocks come back last-first. Walked first-first, neighbours on the cards get
        // neighbouring RAM slots, and the freed blocks are handed out again in ascending order.
        for (&hash, &id) in evicted.hashes.iter().zip(&evicted.block_ids).rev() {
            let block = &mut self.blocks[id as usize];
            debug_assert!(block.ref_count == 0 && block.in_radix);
            block.in_radix = false;
            if let Some(tier) = self.borrower(id) {
                // In CPU RAM already.
                tier.lend_with(id as usize, hash);
                continue;
            }
            if let Some(ref mut l2) = self.hicache
                && let Some(op) = l2.record_evict(hash, id as usize, None, None)
            {
                self.pending_evict_ops.push(op);
            }
            self.make_free(id);
        }
        if let Some(ref mut l2) = self.hicache {
            for (&hash, &last_use) in evicted.hashes.iter().zip(&evicted.last_use) {
                l2.left_the_cards(hash, last_use);
            }
        }
        self.evicted_hashes.extend(evicted.hashes);
        Some(freed)
    }

    /// A prefix is only of use from its first block on, so its last blocks should make room first.
    /// `hashes` runs from the first block to the last.
    pub(crate) fn keep_heads_longest(&mut self, hashes: &[u64]) {
        if self.host_snapshots.is_none() {
            return;
        }
        if let Some(ref mut l2) = self.hicache {
            for &hash in hashes.iter().rev() {
                l2.touch(hash);
            }
        }
    }
}

#[cfg(test)]
#[path = "host_tier_tests.rs"]
mod tests;
