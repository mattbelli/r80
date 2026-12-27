// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — SM8-G128 quantizer + packer (sign-magnitude INT8, one FP16 scale per 128 inputs).
//
// `qweight` is `uint4[k/16][n_pad]` and `scales` is FP16 `uint4[k/128][n_pad/8]`, both in the lane
// order that `mma.m16n8k16` consumes (see `csrc/sm80/kernels/gemm/sm8_common.cuh`). Within each
// 32-bit word the sign of byte `b` sits in byte `(b + 1) % 4`, so the kernel unpacks with one mask.
// A second plane holds the rounding residual of the first: error at most `max|group| * 2^-16`.

use anyhow::{Result, bail};

use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
use crate::pack_qwen4_aux::packer_threads;

pub(crate) const SM8_GROUP: usize = 128;
const TILE: usize = 64;
/// 1.5 * 2^23: adding it rounds to the nearest integer and leaves that integer in the low bits.
const ROUND_MAGIC: f32 = 12_582_912.0;

/// One packed projection. `lo` is present when two planes were requested.
#[derive(Debug)]
pub(crate) struct Sm8Packed {
    pub(crate) qweight: Vec<u8>,
    pub(crate) scales: Vec<u8>,
    pub(crate) lo: Option<(Vec<u8>, Vec<u8>)>,
    pub(crate) n_pad: usize,
}

/// Byte offset of (row, col) inside one 64-row x 16-column tile step.
const fn tile_byte(row: usize, col: usize) -> usize {
    let (jj, r16) = (row / 16, row % 16);
    let (g, half) = (r16 & 7, r16 >> 3);
    let (c, hi, odd) = ((col & 7) >> 1, col >> 3, col & 1);
    (8 * g + 2 * c + (jj >> 1)) * 16 + ((((jj & 1) << 1) | half) * 4) + hi + 2 * odd
}

/// FP16 element offset of `row` inside one 64-row scale tile.
const fn tile_scale(row: usize) -> usize {
    let (jj, r16) = (row / 16, row % 16);
    (r16 & 7) * 8 + 2 * jj + (r16 >> 3)
}

const BYTE_AT: [[u16; 16]; TILE] = {
    let mut t = [[0u16; 16]; TILE];
    let mut r = 0;
    while r < TILE {
        let mut c = 0;
        while c < 16 {
            t[r][c] = tile_byte(r, c) as u16;
            c += 1;
        }
        r += 1;
    }
    t
};

/// Smallest FP16 value that is `>= x`, so the largest weight of a group never clips.
fn fp16_ceil(x: f32) -> u16 {
    let h = f32_to_f16(x);
    if f16_to_f32(h) < x { h + 1 } else { h }
}

/// Quantizes one 128-value group in place: `vals` becomes the residual. Returns the FP16 scale.
fn quant_group(vals: &mut [f32; SM8_GROUP], out: &mut [u8; SM8_GROUP]) -> Result<u16> {
    let amax = vals.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    if !vals.iter().all(|v| v.is_finite()) {
        bail!("SM8 pack: non-finite weight");
    }
    let bits = fp16_ceil(amax / 127.0);
    let scale = f16_to_f32(bits);
    if !scale.is_finite() {
        bail!("SM8 pack: group maximum {amax} overflows the FP16 scale");
    }
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    for (v, q) in vals.iter_mut().zip(out.iter_mut()) {
        let mag = (v.abs() * inv).min(127.0) + ROUND_MAGIC;
        let mag = mag - ROUND_MAGIC;
        let neg = *v < 0.0 && mag > 0.0;
        *q = (mag as u8) | (u8::from(neg) << 7);
        *v -= if neg { -mag * scale } else { mag * scale };
    }
    Ok(bits)
}

struct PlaneOut<'a> {
    q: &'a mut [u8],
    s: &'a mut [u8],
}

/// Packs input columns `[kg * 128, +128)` of every row into its contiguous output slices.
fn pack_group_column(
    rows: &[f32],
    (n, k, kg): (usize, usize, usize),
    planes: &mut [PlaneOut<'_>],
) -> Result<()> {
    let n_pad = n.next_multiple_of(TILE);
    let mut q = [0u8; SM8_GROUP];
    for row in 0..n {
        let (tile, r) = (row / TILE, row % TILE);
        let start = row * k + kg * SM8_GROUP;
        let mut vals = [0.0f32; SM8_GROUP];
        vals.copy_from_slice(&rows[start..start + SM8_GROUP]);
        for plane in planes.iter_mut() {
            let bits = quant_group(&mut vals, &mut q)?;
            let so = (tile * TILE + tile_scale(r)) * 2;
            plane.s[so..so + 2].copy_from_slice(&bits.to_le_bytes());
            for (step, bytes) in q.chunks_exact(16).enumerate() {
                let base = (step * n_pad + tile * TILE) * 16;
                // Buffers start zeroed and every bit is written once.
                for (b, &at) in bytes.iter().zip(&BYTE_AT[r]) {
                    let at = base + usize::from(at);
                    plane.q[at] |= b & 0x7F;
                    plane.q[(at & !3) | ((at + 1) & 3)] |= b & 0x80;
                }
            }
        }
    }
    Ok(())
}

/// Quantizes row-major `[n, k]` weights to SM8-G128 with one or two planes. Rows are zero-padded to
/// a multiple of 64; `k` must be a multiple of 128.
pub(crate) fn sm8_quant_pack(rows: &[f32], n: usize, k: usize, planes: u8) -> Result<Sm8Packed> {
    if n == 0 || k == 0 || !k.is_multiple_of(SM8_GROUP) || !matches!(planes, 1 | 2) {
        bail!("SM8 pack: unsupported shape [{n}, {k}] with {planes} plane(s)");
    }
    if n.checked_mul(k) != Some(rows.len()) {
        bail!("SM8 pack: {} values for shape [{n}, {k}]", rows.len());
    }
    let n_pad = n.next_multiple_of(TILE);
    let groups = k / SM8_GROUP;
    let two = planes == 2;
    let (mut q0, mut s0) = (vec![0u8; n_pad * k], vec![0u8; n_pad * groups * 2]);
    let (mut q1, mut s1) = if two {
        (vec![0u8; n_pad * k], vec![0u8; n_pad * groups * 2])
    } else {
        (Vec::new(), Vec::new())
    };

    let (qb, sb) = (n_pad * SM8_GROUP, n_pad * 2);
    let mut lo = q1.chunks_mut(qb).zip(s1.chunks_mut(sb));
    let mut jobs: Vec<(usize, Vec<PlaneOut<'_>>)> = Vec::with_capacity(groups);
    for (kg, (q, s)) in q0.chunks_mut(qb).zip(s0.chunks_mut(sb)).enumerate() {
        let mut out = vec![PlaneOut { q, s }];
        if let Some((q, s)) = lo.next() {
            out.push(PlaneOut { q, s });
        }
        jobs.push((kg, out));
    }
    let threads = packer_threads().clamp(1, groups);
    let per = groups.div_ceil(threads);
    std::thread::scope(|scope| -> Result<()> {
        let workers: Vec<_> = jobs
            .chunks_mut(per)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter_mut()
                        .try_for_each(|(kg, out)| pack_group_column(rows, (n, k, *kg), out))
                })
            })
            .collect();
        for w in workers {
            w.join()
                .map_err(|_| anyhow::anyhow!("SM8 pack worker panicked"))??;
        }
        Ok(())
    })?;
    drop(jobs);
    Ok(Sm8Packed {
        qweight: q0,
        scales: s0,
        lo: two.then_some((q1, s1)),
        n_pad,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn value(seed: &mut u32) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        (*seed as f32 / u32::MAX as f32 - 0.5) * 0.07
    }

    /// Independent decoder written from the kernel's lane formulas, not from `tile_byte`.
    pub(crate) fn unpack(q: &[u8], s: &[u8], n_pad: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_pad * k];
        for k16 in 0..k / 16 {
            for tile in 0..n_pad / 64 {
                for lane in 0..32usize {
                    let (g, c) = (lane >> 2, lane & 3);
                    let dst = (k16 * n_pad + tile * 64 + 2 * lane) * 16;
                    for jj in 0..4 {
                        for half in 0..2 {
                            let row = tile * 64 + g + 16 * jj + 8 * half;
                            let word = dst + (2 * jj + half) * 4;
                            let so =
                                ((k16 / 8) * (n_pad / 8) + tile * 8 + g) * 16 + (2 * jj + half) * 2;
                            let sc = f16_to_f32(u16::from_le_bytes([s[so], s[so + 1]]));
                            for (b, kk) in [2 * c, 2 * c + 8, 2 * c + 1, 2 * c + 9]
                                .into_iter()
                                .enumerate()
                            {
                                let mag = f32::from(q[word + b] & 0x7F) * sc;
                                let neg = q[word + (b + 1) % 4] & 0x80 != 0;
                                out[row * k + k16 * 16 + kk] = if neg { -mag } else { mag };
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn packs_one_and_two_planes_within_the_stated_bound() {
        let (n, k) = (84usize, 384usize);
        let mut seed = 0x1CA7_5EED;
        let mut w: Vec<f32> = (0..n * k).map(|_| value(&mut seed)).collect();
        w[5 * k..5 * k + 128].fill(0.0); // all-zero group
        w[7 * k..7 * k + 128].iter_mut().for_each(|v| *v *= 1e-3); // subnormal FP16 scales
        let p = sm8_quant_pack(&w, n, k, 2).unwrap();
        assert_eq!(p.n_pad, 128);
        assert_eq!((p.qweight.len(), p.scales.len()), (128 * k, 128 * 3 * 2));
        let hi = unpack(&p.qweight, &p.scales, p.n_pad, k);
        let (ql, sl) = p.lo.as_ref().unwrap();
        let lo = unpack(ql, sl, p.n_pad, k);
        for row in 0..p.n_pad {
            for g in 0..k / 128 {
                let at = |c: usize| row * k + g * 128 + c;
                if row >= n {
                    assert!((0..128).all(|c| hi[at(c)] == 0.0 && lo[at(c)] == 0.0));
                    continue;
                }
                let amax = (0..128).fold(0.0f32, |a, c| a.max(w[at(c)].abs()));
                for c in 0..128 {
                    let (x, e1) = (w[at(c)], (w[at(c)] - hi[at(c)]).abs());
                    let e2 = (x - hi[at(c)] - lo[at(c)]).abs();
                    assert!(e1 <= amax / 254.0 * 1.02 + 3.1e-8, "plane 1: {x} err {e1}");
                    assert!(
                        e2 <= amax / 64_516.0 * 1.05 + 3.1e-8,
                        "plane 2: {x} err {e2}"
                    );
                }
            }
        }
        let one = sm8_quant_pack(&w, n, k, 1).unwrap();
        assert!(one.lo.is_none() && one.qweight == p.qweight && one.scales == p.scales);
    }

    #[test]
    fn rejects_bad_shapes_and_non_finite_weights() {
        assert!(sm8_quant_pack(&[0.0; 64 * 100], 64, 100, 1).is_err());
        assert!(sm8_quant_pack(&[0.0; 128], 2, 128, 1).is_err());
        assert!(sm8_quant_pack(&[0.0; 128], 1, 128, 3).is_err());
        let mut w = [0.0f32; 128];
        w[9] = f32::NAN;
        assert!(sm8_quant_pack(&w, 1, 128, 1).is_err());
    }
}
