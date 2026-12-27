// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Blocks that the pool lends to the RAM tier: their rows lie in CPU RAM anyway, so while no sequence needs
// them they are places for what has left the cards.
//
// A lent block comes back in one of three ways: empty, with its content moved to another place first, or with the content
// that the sequence taking it wants.

use std::cmp::Reverse;

use super::{HiCacheEvictOp, L2BlockEntry, L2HostHiCache, LENT_BLOCKS};

impl L2HostHiCache {
    /// The pool has no use for its block `block` for now, so it is a place for one here.
    pub(crate) fn lend(&mut self, block: usize) {
        self.lent_free.push(Reverse(block));
        self.max_slots += 1;
        self.max_bytes += self.bytes_per_block;
    }

    /// The same for a block that holds the content of `block_hash`. It stays where it is.
    pub(crate) fn lend_with(&mut self, block: usize, block_hash: u64) {
        if self.entries.contains_key(&block_hash) {
            return self.lend(block);
        }
        self.max_slots += 1;
        self.max_bytes += self.bytes_per_block;
        self.l2_bytes_used += self.bytes_per_block;
        self.lent_used.insert(block, block_hash);
        let entry = L2BlockEntry {
            slot_id: LENT_BLOCKS + block,
            dcp_shard: 0,
            kv_bytes: self.bytes_per_block,
            gdn_snapshot_slot: None,
            gdn_payload: None,
            generation: 0,
            last_tick: 0,
            hit_count: 0,
            in_flight_pins: 0,
            last_use: 0,
        };
        self.entries.insert(block_hash, entry);
        self.touch(block_hash);
    }

    /// Lent blocks that can go back at any time.
    #[inline]
    pub(crate) fn lent_blocks(&self) -> usize {
        self.lent_free.len() + self.lent_used.len() - self.lent_pinned
    }

    /// Gives up to `most` lent blocks back to the pool, those without content if there are any. For each of the others,
    /// what was used longest ago is dropped. If that was somewhere else, the content moves there: copies that the pool
    /// has to make before anything else happens to these blocks.
    pub(crate) fn give_back(&mut self, most: usize) -> (Vec<usize>, Vec<HiCacheEvictOp>) {
        let free = std::iter::from_fn(|| self.lent_free.pop());
        let mut blocks: Vec<usize> = free.take(most).map(|Reverse(block)| block).collect();
        let mut moves = Vec::new();
        if blocks.is_empty() && self.lent_blocks() > 0 {
            let used = self.lent_used.iter().map(|(&block, &hash)| (block, hash));
            let may_go = used.filter(|&(_, hash)| self.in_flight_pins(hash) == 0);
            let mut may_go = may_go.take(most).collect::<Vec<_>>().into_iter();
            while blocks.len() < most && self.lent_blocks() > 0 {
                let mut place = self.own_place();
                if place.is_none() && self.evict_one_lru(None) {
                    if let Some(Reverse(block)) = self.lent_free.pop() {
                        blocks.push(block);
                        continue;
                    }
                    place = self.own_place();
                }
                let next = may_go.find(|(block, hash)| self.lent_used.get(block) == Some(hash));
                let (Some(place), Some((block, block_hash))) = (place, next) else {
                    self.free_slots.extend(place);
                    break;
                };
                self.lent_used.remove(&block);
                if let Some(entry) = self.entries.get_mut(&block_hash) {
                    entry.slot_id = place;
                }
                blocks.push(block);
                moves.push(HiCacheEvictOp {
                    block_hash,
                    l1_block_id: block,
                    l2_slot_id: place,
                    gdn_snapshot_slot: None,
                    host_snapshot_slot: None,
                });
            }
        }
        self.max_slots -= blocks.len();
        self.max_bytes -= blocks.len() * self.bytes_per_block;
        (blocks, moves)
    }

    /// Gives the lent block that holds the content of `block_hash` back to the pool, content and all.
    pub(crate) fn give_back_with(&mut self, block_hash: u64) -> Option<usize> {
        let block = self.slot_of(block_hash)?.checked_sub(LENT_BLOCKS)?;
        self.take_out(block_hash)?;
        self.max_slots -= 1;
        self.max_bytes -= self.bytes_per_block;
        self.l2_prefetch_hits += 1;
        Some(block)
    }
}
