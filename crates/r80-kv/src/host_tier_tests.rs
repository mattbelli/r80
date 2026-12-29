// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Tests of the CPU RAM tier that stores blocks and snapshots apart.

use std::time::Duration;

use super::HostTierSize;
use crate::block_pool::PagedKvPool;
use crate::hicache::LENT_BLOCKS;
use crate::prefix_state::HybridStateKind;
use crate::radix_cache::PrefixKey;

const IDLE: Duration = Duration::from_secs(30);
const SIZE: HostTierSize = HostTierSize {
    blocks: 32,
    block_bytes: 1_000,
    snapshots: 4,
    snapshot_bytes: 50_000,
};

fn pool(card_blocks: usize, size: HostTierSize) -> PagedKvPool {
    let mut pool = PagedKvPool::new(card_blocks, 4, true);
    pool.enable_state_unit_eviction();
    pool.enable_host_tier(size);
    pool
}

/// Reads a prompt of whole blocks into the pool and lets go of it again.
fn read(pool: &mut PagedKvPool, seq: u64, tokens: &[i32]) -> Vec<u64> {
    pool.register_sequence(seq, tokens, true).unwrap();
    pool.append_slots(seq, tokens.len()).unwrap();
    pool.commit_prefix_blocks(seq, tokens);
    pool.free_sequence(seq);
    PrefixKey::from_tokens(tokens, 4).as_slice().to_vec()
}

#[test]
fn there_is_room_for_a_snapshot_every_4096_tokens() {
    // DeepSeek-V4.1: a snapshot weighs as much as 3,500 tokens of context.
    let size = HostTierSize::split(8 << 30, 27_200, 5_935_104);
    assert_eq!((size.blocks, size.snapshots), (170_701, 665));
    assert!(size.bytes() <= 8 << 30);
    assert!(HostTierSize::split(6_000_000, 27_200, 5_935_104).is_empty());
    let smaller = HostTierSize::split(4 << 30, 27_200, 5_935_104);
    assert_eq!(size.min(smaller), smaller);
    // GLM-5.4 behind its loop: 342 tokens. The stage before it has nothing to keep per snapshot
    // and leaves their number to the other one.
    let last = HostTierSize::split(16 << 30, 593_280, 12_660_736);
    assert_eq!((last.blocks, last.snapshots), (26_738, 104));
    let first = HostTierSize::split(4 << 30, 181_248, 0);
    assert_eq!((first.blocks, first.snapshots), (23_696, 23_696));
    let both = first.min(last);
    assert_eq!((both.blocks, both.snapshots), (23_696, 104));
}

#[test]
fn a_snapshot_goes_to_ram_while_its_blocks_stay_on_the_cards() {
    let mut pool = pool(16, SIZE);
    let tokens: Vec<i32> = (0..32).collect();
    let hashes = read(&mut pool, 1, &tokens);
    assert!(pool.attach_state_anchor(hashes[7]));

    let freed = pool.reclaim_unit_evicted_state(hashes[7], &HybridStateKind::GdnSlot(9), true);
    assert_eq!(freed, 0);
    assert_eq!(pool.radix_cached_blocks(), 8);
    let ops = pool.take_evict_ops();
    assert_eq!(ops.len(), 1, "no block moves");
    assert_eq!(ops[0].gdn_snapshot_slot, Some(9));
    let host_slot = ops[0].host_snapshot_slot.unwrap();

    let found = pool.peek_prefix_keys_with_l2(&hashes);
    assert_eq!((found.l1_blocks, found.l2_blocks), (8, 0));
    assert_eq!(pool.deepest_host_snapshot(&found, |_| true), Some(8));
    let restore = pool.plan_snapshot_restore(hashes[7], 3).unwrap();
    assert_eq!(restore.host_snapshot_slot, Some(host_slot));
    assert_eq!(restore.dst_gdn_snapshot_slot, Some(3));

    // Sent again, it is already there.
    pool.unpin_hicache_prefetch_ops(&[restore]);
    pool.reclaim_unit_evicted_state(hashes[7], &HybridStateKind::GdnSlot(3), true);
    assert!(pool.take_evict_ops().is_empty());
}

#[test]
fn neighbouring_blocks_leave_and_return_as_neighbours() {
    let mut pool = pool(16, SIZE);
    let first = read(&mut pool, 1, &(0..64).collect::<Vec<i32>>());
    read(&mut pool, 2, &(100..104).collect::<Vec<i32>>());

    let out = pool.take_evict_ops();
    assert_eq!(out.len(), 16, "one run, not one block");
    for (i, op) in out.iter().enumerate() {
        assert_eq!((op.l1_block_id, op.l2_slot_id), (i, i));
    }
    assert_eq!(pool.take_evicted_hashes().len(), 16);
    let found = pool.peek_prefix_keys_with_l2(&first);
    assert_eq!((found.l1_blocks, found.l2_blocks), (0, 16));

    let key = PrefixKey::from_tokens(&(0..64).collect::<Vec<i32>>(), 4);
    let (hit, back) = pool
        .register_sequence_with_l2_key(3, &key, 65, 12, |_| None)
        .unwrap();
    assert_eq!(hit.cached_blocks, 12);
    for pair in back.windows(2) {
        assert_eq!(pair[1].l2_slot_id, pair[0].l2_slot_id + 1);
        assert_eq!(pair[1].dst_l1_block_id, pair[0].dst_l1_block_id + 1);
    }
}

#[test]
fn a_full_ram_tier_drops_the_end_of_a_prefix_first() {
    let mut pool = pool(8, HostTierSize { blocks: 12, ..SIZE });
    let old = read(&mut pool, 1, &(0..32).collect::<Vec<i32>>());
    let newer = read(&mut pool, 2, &(100..132).collect::<Vec<i32>>());
    read(&mut pool, 3, &(200..204).collect::<Vec<i32>>());

    let l2 = pool.hicache().unwrap();
    let kept: Vec<bool> = old.iter().map(|&h| l2.contains(h)).collect();
    assert_eq!(kept, [true, true, true, true, false, false, false, false]);
    assert!(newer.iter().all(|&h| l2.contains(h)));
}

/// Blocks that a sequence of `tokens` words gets.
fn blocks_of(pool: &mut PagedKvPool, seq: u64, tokens: &[i32]) -> Vec<i32> {
    pool.register_sequence(seq, tokens, true).unwrap();
    pool.append_slots(seq, tokens.len()).unwrap();
    pool.block_table(seq).unwrap().to_vec()
}

#[test]
fn idle_blocks_leave_the_cards_before_work_goes_to_ram() {
    let mut pool = pool(16, SIZE);
    pool.set_blocks_on_card(8, IDLE);
    let a_while = |pool: &mut PagedKvPool| pool.radix.started -= 2 * IDLE;
    let old = read(&mut pool, 1, &(0..32).collect::<Vec<i32>>());
    assert!(pool.take_evict_ops().is_empty(), "there was room for these");

    // It may go on at any moment, so it keeps its place for a while.
    let blocks = blocks_of(&mut pool, 9, &(300..308).collect::<Vec<i32>>());
    assert_eq!(blocks, [8, 9]);
    assert!(pool.take_evict_ops().is_empty());
    a_while(&mut pool);

    let blocks = blocks_of(&mut pool, 2, &(100..120).collect::<Vec<i32>>());
    assert_eq!(blocks, [0, 1, 2, 3, 4]);
    assert_eq!(pool.take_evict_ops().len(), 8);
    let found = pool.peek_prefix_keys_with_l2(&old);
    assert_eq!((found.l1_blocks, found.l2_blocks), (0, 8));

    // Nobody idle has a place there any more, so the next one gets what is left and then blocks in RAM.
    let blocks = blocks_of(&mut pool, 3, &(200..220).collect::<Vec<i32>>());
    assert_eq!(blocks, [5, 6, 7, 10, 11]);
    assert!(pool.take_evict_ops().is_empty());

    // The old one comes back to the places that the others leave.
    pool.free_sequence(2);
    pool.free_sequence(3);
    a_while(&mut pool);
    let key = PrefixKey::from_tokens(&(0..32).collect::<Vec<i32>>(), 4);
    let (hit, back) = pool
        .register_sequence_with_l2_key(4, &key, 33, 8, |_| None)
        .unwrap();
    assert_eq!(hit.cached_blocks, 8);
    let places: Vec<usize> = back.iter().map(|op| op.dst_l1_block_id).collect();
    assert_eq!(places, [0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn without_a_ram_tier_nothing_is_given_up_for_a_place_on_the_cards() {
    let mut pool = PagedKvPool::new(16, 4, true);
    pool.set_blocks_on_card(8, Duration::ZERO);
    let old = read(&mut pool, 1, &(0..32).collect::<Vec<i32>>());
    let blocks = blocks_of(&mut pool, 2, &(100..112).collect::<Vec<i32>>());
    assert_eq!(blocks, [8, 9, 10]);
    assert_eq!(pool.match_prefix_len(&old), 8);
}

#[test]
fn room_on_the_cards_costs_no_conversation_any_rows() {
    // Two long conversations take turns, and together they need more than the RAM tier has of its own.
    let mut pool = pool(16, HostTierSize { blocks: 12, ..SIZE });
    pool.set_blocks_on_card(8, IDLE);
    let first: Vec<i32> = (0..32).collect();
    let first_keys = read(&mut pool, 1, &first);
    pool.radix.started -= 2 * IDLE;
    let second_keys = read(&mut pool, 2, &(100..132).collect::<Vec<i32>>());
    let where_is = |pool: &PagedKvPool, keys: &[u64]| {
        let found = pool.peek_prefix_keys_with_l2(keys);
        (found.l1_blocks, found.l2_blocks)
    };
    assert_eq!(where_is(&pool, &first_keys), (0, 8));
    pool.radix.started -= 2 * IDLE;

    let key = PrefixKey::from_tokens(&first, 4);
    let (hit, back) = pool
        .register_sequence_with_l2_key(3, &key, 33, 8, |_| None)
        .unwrap();
    assert_eq!((hit.cached_blocks, back.len()), (8, 8));
    let places: Vec<usize> = back.iter().map(|op| op.dst_l1_block_id).collect();
    assert_eq!(places, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(where_is(&pool, &second_keys), (0, 8));

    // Its copies in RAM are the first to go once the rows are back.
    pool.unpin_hicache_prefetch_ops(&back);
    blocks_of(&mut pool, 4, &(200..228).collect::<Vec<i32>>());
    assert_eq!(where_is(&pool, &second_keys), (0, 8));
}

#[test]
fn what_has_left_the_cards_may_use_blocks_that_nobody_needs() {
    let mut pool = pool(16, HostTierSize { blocks: 2, ..SIZE });
    pool.set_blocks_on_card(8, IDLE);
    assert_eq!(pool.free_blocks(), 16);
    let first = read(&mut pool, 1, &(0..32).collect::<Vec<i32>>());
    pool.radix.started -= 2 * IDLE;
    read(&mut pool, 2, &(100..132).collect::<Vec<i32>>());
    let places: Vec<usize> = pool
        .take_evict_ops()
        .iter()
        .map(|op| op.l2_slot_id)
        .collect();
    let lent = |block: usize| LENT_BLOCKS + block;
    let expected = [
        0,
        1,
        lent(8),
        lent(9),
        lent(10),
        lent(11),
        lent(12),
        lent(13),
    ];
    assert_eq!(places, expected);
    assert_eq!((pool.free_blocks(), pool.l2_cached_blocks()), (16, 8));

    // Work that the cards have no room for gets them back: those without content, then those used longest ago.
    assert_eq!(blocks_of(&mut pool, 3, &[1; 8]), [14, 15]);
    assert_eq!(pool.peek_prefix_keys_with_l2(&first).l2_blocks, 8);
    assert_eq!(blocks_of(&mut pool, 4, &[2; 4]), [8]);
    assert_eq!(pool.peek_prefix_keys_with_l2(&first).l2_blocks, 2);
    assert_eq!(pool.free_blocks(), 13);
    pool.free_sequence(3);
    pool.free_sequence(4);
    assert_eq!(pool.free_blocks(), 16);
}

#[test]
fn what_the_cards_have_no_room_for_comes_back_without_a_copy() {
    let mut pool = pool(16, HostTierSize { blocks: 8, ..SIZE });
    pool.set_blocks_on_card(8, IDLE);
    let long: Vec<i32> = (0..56).collect();
    let keys = read(&mut pool, 1, &long);
    pool.radix.started -= 2 * IDLE;
    assert_eq!(blocks_of(&mut pool, 2, &[1; 32]), [0, 1, 2, 3, 4, 5, 6, 7]);
    pool.free_sequence(2);
    let found = pool.peek_prefix_keys_with_l2(&keys);
    assert_eq!((found.l1_blocks, found.l2_blocks), (0, 14));
    assert_eq!(pool.take_evict_ops().len(), 8);

    // Its first eight blocks were on the cards. The last six have never moved.
    let key = PrefixKey::from_tokens(&long, 4);
    let (hit, back) = pool
        .register_sequence_with_l2_key(3, &key, 57, 14, |_| None)
        .unwrap();
    assert_eq!(hit.cached_blocks, 14);
    let to: Vec<usize> = back.iter().map(|op| op.dst_l1_block_id).collect();
    assert_eq!(to, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert!(back.iter().all(|op| op.l2_slot_id < 8));
    let table: Vec<i32> = (0..14).collect();
    assert_eq!(pool.seqs[&3].block_table, table);
    assert!(pool.take_evict_ops().is_empty());

    // Then they are the pool's again until the sequence is idle.
    assert_eq!((pool.free_blocks(), pool.l2_cached_blocks()), (2, 8));
    pool.unpin_hicache_prefetch_ops(&back);
    pool.free_sequence(3);
    assert_eq!(pool.free_blocks(), 16);
}
