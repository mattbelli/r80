// SPDX-License-Identifier: Apache-2.0
// Unit tests for Muse-Glimmer 1.5 bounded SWA-2048 modulo-ring tail coverage & disjointness.

use super::*;
use std::collections::HashSet;

#[test]
fn swa_2048_unaligned_live_tail_covers_every_visible_token_for_main_and_df_rings() {
    let block_size = 16usize;
    let window = 2048usize;
    let tail = MuseGlimmerSwaLayout::compute_tail_blocks(window, block_size);
    assert_eq!(tail, 129);
    let main_ring = MuseGlimmerSwaLayout::compute_main_ring_blocks(window, 2048, block_size);
    assert_eq!(main_ring, 257);
    let df_ring = MuseGlimmerSwaLayout::compute_df_ring_blocks(window, 15, block_size);
    assert_eq!(df_ring, 131);

    for ring_blocks in [main_ring, df_ring] {
        let ring_base = 3 * ring_blocks;
        for base in [0usize, 16, 2048, 2064, 4096, 6144, 12_288, 65_536] {
            for off in 0..block_size {
                let seq_len = base + off;
                if seq_len == 0 {
                    continue;
                }
                let (start_blk, count) =
                    live_tail_block_range(seq_len, window, block_size, tail).unwrap();
                assert!(count <= tail);
                let runs = ring_tail_runs(ring_base, ring_blocks, start_blk, count);
                assert_eq!(runs[0].2 + runs[1].2, count);

                let mut copied = HashSet::new();
                for (phys_start, _snap_off, len) in runs {
                    for p in phys_start..(phys_start + len) {
                        assert!(p >= ring_base && p < ring_base + ring_blocks);
                        assert!(copied.insert(p), "duplicate physical block {p}");
                    }
                }
                let lo_tok = seq_len.saturating_sub(window);
                let hi_tok = seq_len - 1;
                for tok in [lo_tok, lo_tok + 1, (lo_tok + hi_tok) / 2, hi_tok] {
                    let lb = tok / block_size;
                    assert!(lb >= start_blk && lb < start_blk + count);
                    let phys = ring_base + (lb % ring_blocks);
                    assert!(copied.contains(&phys));
                }
            }
        }
    }
}

#[test]
fn main_ring_is_collision_free_across_2048_prefill_chunks_and_df_ring_across_k15_rounds() {
    let bs = 16usize;
    let w = 2048usize;
    let main_ring = MuseGlimmerSwaLayout::compute_main_ring_blocks(w, 2048, bs);
    // For any chunk of length C <= 2048 starting at P, [lo_blk ..= hi_blk] must map injectively mod main_ring.
    for p in [0usize, 15, 2048, 2049, 4096, 6144, 12_288, 32_768] {
        let lo_tok = p.saturating_sub(w - 1);
        let hi_tok = p + 2048 - 1;
        let lo_blk = lo_tok / bs;
        let hi_blk = hi_tok / bs;
        let mut seen = HashSet::new();
        for lb in lo_blk..=hi_blk {
            assert!(
                seen.insert(lb % main_ring),
                "main ring collision at p={p} lb={lb} mod {main_ring}"
            );
        }
    }

    // For DFlash-2 k=15 (k1=16) verify/draft at any base position p, [p-(w-1) ..= p+15] must be injective mod df_ring.
    let df_ring = MuseGlimmerSwaLayout::compute_df_ring_blocks(w, 15, bs);
    for p in 2040usize..2096 {
        let lo_blk = p.saturating_sub(w - 1) / bs;
        let hi_blk = (p + 15) / bs;
        let mut seen = HashSet::new();
        for lb in lo_blk..=hi_blk {
            assert!(
                seen.insert(lb % df_ring),
                "df ring collision at p={p} lb={lb} mod {df_ring}"
            );
        }
    }
}
