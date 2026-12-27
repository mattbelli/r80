// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Prefix snapshots kept in CPU RAM, apart from the context blocks they end.
//
// A model with recurrent state can only resume a prompt where a snapshot of that state exists.
// The cards hold few snapshots, but the context blocks around one often stay on the cards long
// after its slot was needed for another. This index therefore remembers snapshots by the hash of
// the block they end, whether that block lives on the cards or in CPU RAM.

use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy)]
struct HostSnapshot {
    slot: usize,
    age: u64,
    restores_in_flight: u32,
}

/// Which snapshot sits in which CPU RAM slot; the least recently used one makes room.
#[derive(Debug)]
pub struct HostSnapshotStore {
    capacity: usize,
    entries: HashMap<u64, HostSnapshot>,
    by_age: BTreeMap<u64, u64>,
    free_slots: Vec<usize>,
    clock: u64,
    saves: u64,
    restores: u64,
}

impl HostSnapshotStore {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            by_age: BTreeMap::new(),
            free_slots: (0..capacity).rev().collect(),
            clock: 0,
            saves: 0,
            restores: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn saves(&self) -> u64 {
        self.saves
    }

    #[inline]
    pub fn restores(&self) -> u64 {
        self.restores
    }

    #[inline]
    pub fn contains(&self, block_hash: u64) -> bool {
        self.entries.contains_key(&block_hash)
    }

    /// Marks a snapshot as just used.
    pub fn touch(&mut self, block_hash: u64) -> bool {
        let Some(entry) = self.entries.get_mut(&block_hash) else {
            return false;
        };
        self.clock += 1;
        self.by_age.remove(&entry.age);
        entry.age = self.clock;
        self.by_age.insert(entry.age, block_hash);
        true
    }

    /// Takes a RAM slot for a snapshot that is about to be copied off the cards. `None` when it is
    /// already stored (a hash always names the same text), or when every slot is being read.
    pub fn store(&mut self, block_hash: u64) -> Option<usize> {
        if self.touch(block_hash) {
            return None;
        }
        let slot = match self.free_slots.pop() {
            Some(slot) => slot,
            None => self.drop_oldest()?,
        };
        self.clock += 1;
        self.entries.insert(
            block_hash,
            HostSnapshot {
                slot,
                age: self.clock,
                restores_in_flight: 0,
            },
        );
        self.by_age.insert(self.clock, block_hash);
        self.saves += 1;
        Some(slot)
    }

    /// Returns the RAM slot to read `block_hash` from and holds it until [`Self::restored`].
    pub fn start_restore(&mut self, block_hash: u64) -> Option<usize> {
        self.touch(block_hash);
        let entry = self.entries.get_mut(&block_hash)?;
        entry.restores_in_flight += 1;
        self.restores += 1;
        Some(entry.slot)
    }

    /// The copy started by [`Self::start_restore`] is queued on the cards.
    pub fn restored(&mut self, block_hash: u64) {
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.restores_in_flight = entry.restores_in_flight.saturating_sub(1);
        }
    }

    fn drop_oldest(&mut self) -> Option<usize> {
        let (&age, &hash) = self.by_age.iter().find(|&(_, hash)| {
            self.entries
                .get(hash)
                .is_some_and(|e| e.restores_in_flight == 0)
        })?;
        self.by_age.remove(&age);
        self.entries.remove(&hash).map(|e| e.slot)
    }
}

#[cfg(test)]
mod tests {
    use super::HostSnapshotStore;

    #[test]
    fn the_least_recently_used_snapshot_makes_room() {
        let mut store = HostSnapshotStore::new(2);
        let first = store.store(1).unwrap();
        let second = store.store(2).unwrap();
        assert_ne!(first, second);
        assert_eq!(store.store(1), None, "already stored: no second copy");
        assert_eq!(store.store(3), Some(second), "2 was used least recently");
        assert!(store.contains(1) && store.contains(3) && !store.contains(2));
        assert_eq!((store.len(), store.saves()), (2, 3));
    }

    #[test]
    fn a_snapshot_being_read_keeps_its_slot() {
        let mut store = HostSnapshotStore::new(2);
        let first = store.store(1).unwrap();
        let second = store.store(2).unwrap();
        assert_eq!(store.start_restore(1), Some(first));
        assert_eq!(store.start_restore(2), Some(second));
        assert_eq!(store.store(3), None, "both slots are being read");
        store.restored(1);
        assert_eq!(store.store(3), Some(first));
        assert_eq!(store.start_restore(1), None);
        assert_eq!(store.restores(), 2);
    }

    #[test]
    fn an_empty_store_keeps_nothing() {
        let mut store = HostSnapshotStore::new(0);
        assert_eq!(store.store(1), None);
        assert!(store.is_empty() && !store.contains(1));
    }
}
