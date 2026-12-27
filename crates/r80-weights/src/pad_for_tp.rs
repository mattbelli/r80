// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Model-agnostic TP-dimension padding helpers (`pad_for_tp`) for TP=3 and any
// non-dividing TP world size (zero-pad 2D rows/cols, group-head dup, GDP Householder, vocab).

use anyhow::{Result, bail};

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

#[inline]
pub(crate) fn lcm(a: usize, b: usize) -> usize {
    (a / gcd(a, b)) * b
}

/// Computes `lcm(align, tp)`-aligned padded dimension when `dim` isn't cleanly shardable
/// across `tp` with per-rank alignment `align`.
#[inline]
pub(crate) fn pad_dim_for_tp(dim: usize, align: usize, tp: usize) -> usize {
    let a = align.max(1);
    if tp <= 1 || (dim.is_multiple_of(tp) && (dim / tp).is_multiple_of(a)) {
        return dim;
    }
    let step = lcm(a, tp);
    dim.next_multiple_of(step)
}

/// Computes padded head count preserving `group_size`-head grouping (e.g. `64 -> 72` at TP=3
/// with `group_size = 8`, adding 1 duplicated head group).
pub(crate) fn pad_grouped_heads_for_tp(
    heads: usize,
    group_size: usize,
    tp: usize,
) -> Result<(usize, usize)> {
    if heads.is_multiple_of(tp) {
        return Ok((heads, 0));
    }
    let gs = group_size.max(1);
    if heads.is_multiple_of(gs) {
        let groups = heads / gs;
        let pad_groups = (tp - (groups % tp)) % tp;
        return Ok(((groups + pad_groups) * gs, pad_groups));
    }
    bail!("head count {heads} (group_size={gs}) cannot be padded cleanly for tp={tp}");
}

/// Pads `vocab` up to `lcm(align, tp)` when `!vocab.is_multiple_of(tp)` (e.g. `129280 -> 129408`,
/// `262144 -> 262272` at TP=3 with `align = 64`).
#[inline]
pub(crate) fn pad_vocab_for_tp(vocab: usize, align: usize, tp: usize) -> usize {
    if tp <= 1 || vocab.is_multiple_of(tp) {
        return vocab;
    }
    pad_dim_for_tp(vocab, align, tp)
}

/// Pads a 2D row-major buffer `[rows, cols]` along `axis` (`0` = rows, `1` = cols) with fill byte
/// `pad_byte` (`0` for FP16/BF16/FP8/MXFP4 weights, `127` for UE8M0 scales, `0x38` for NVFP4).
pub(crate) fn pad_2d_bytes(
    raw: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
    axis: usize,
    new_dim: usize,
    pad_byte: u8,
) -> Vec<u8> {
    if axis == 0 {
        if new_dim <= rows {
            return raw.to_vec();
        }
        let mut out = vec![pad_byte; new_dim * cols * elem_bytes];
        out[..raw.len()].copy_from_slice(raw);
        out
    } else {
        if new_dim <= cols {
            return raw.to_vec();
        }
        let src_row_b = cols * elem_bytes;
        let dst_row_b = new_dim * elem_bytes;
        let mut out = vec![pad_byte; rows * dst_row_b];
        for r in 0..rows {
            out[r * dst_row_b..r * dst_row_b + src_row_b]
                .copy_from_slice(&raw[r * src_row_b..(r + 1) * src_row_b]);
        }
        out
    }
}

/// Zero-pads a Householder tensor along the head axis (`orig_h -> pad_h`), respecting
/// `heads_major = true` (`[H, R, D]`) vs `false` (`[R, H, D]`).
pub(crate) fn pad_householder_heads(
    raw: &[u8],
    orig_h: usize,
    pad_h: usize,
    householder: usize,
    head_dim: usize,
    row_bytes_per_elem: usize,
    heads_major: bool,
) -> Vec<u8> {
    if pad_h <= orig_h {
        return raw.to_vec();
    }
    let hd_b = head_dim * row_bytes_per_elem;
    if heads_major {
        let mut out = vec![0u8; pad_h * householder * hd_b];
        out[..raw.len()].copy_from_slice(raw);
        out
    } else {
        let src_hh = orig_h * hd_b;
        let dst_hh = pad_h * hd_b;
        let mut out = vec![0u8; householder * dst_hh];
        for hh in 0..householder {
            out[hh * dst_hh..hh * dst_hh + src_hh]
                .copy_from_slice(&raw[hh * src_hh..(hh + 1) * src_hh]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_for_tp3_covers_all_model_geometries() {
        assert_eq!(pad_dim_for_tp(32, 1, 3), 33);
        assert_eq!(pad_dim_for_tp(40, 1, 3), 42);
        assert_eq!(pad_dim_for_tp(22_528, 64, 3), 22_656);
        assert_eq!(22_656 / 3, 7_552);
        assert_eq!(7_552 % 64, 0);
        assert_eq!(pad_dim_for_tp(7_168, 64, 3), 7_296);
        assert_eq!(pad_dim_for_tp(1_536, 64, 3), 1_536);
        assert_eq!(pad_vocab_for_tp(129_280, 64, 3), 129_408);
        assert_eq!(pad_vocab_for_tp(262_144, 64, 3), 262_272);
        assert_eq!(pad_grouped_heads_for_tp(64, 8, 3).unwrap(), (72, 1));
        assert_eq!(pad_grouped_heads_for_tp(64, 8, 4).unwrap(), (64, 0));
    }
}
