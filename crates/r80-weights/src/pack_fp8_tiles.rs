// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FP8 E4M3 and FP6 E2M3 matrices in the tiles of `onecat_gemm_fp8_tiles`.

//! A tile holds 32 rows and 64 columns: the codes row by row, then two biased exponents per row, the scales of 32
//! columns each. The card puts the tiles into its own order when it loads them.
//!
//! E4M3 can say 15 powers of two, but nearly all numbers of a block lie within the largest four. E2M3 keeps the three
//! mantissa bits and those four: three of four numbers stay as they are, the others move by at most half the step
//! that the largest numbers next to them have a quarter of.

use std::ops::{Range, RangeInclusive};
use std::sync::LazyLock;

use anyhow::{Context, Result, ensure};

use crate::pack_ops::{f32_to_fp8_e4m3, fp8_e4m3_to_f32};

const TILE_ROWS: usize = 32;
const TILE_COLS: usize = 64;
/// Columns that share a scale.
pub(crate) const SCALE_COLS: usize = 32;
/// Biased exponents of the scales that the kernels take: 2^-30 to 2^-1.
const EXPONENTS: RangeInclusive<u8> = 97..=126;
const LARGEST_CODE: f32 = 448.0;
/// The same for E2M3: 2^-28 to 2^1.
const SIX_BIT_EXPONENTS: RangeInclusive<u8> = 99..=128;
/// The most that six bits may cost a matrix, as a part of its sum of squares: about what the FP8 release lost before.
pub(crate) const SIX_BIT_LOSS: f64 = 5e-4;

fn power_of_two(exponent: u8) -> f32 {
    2f32.powi(i32::from(exponent) - 127)
}

/// The size of an E4M3 number in units of its smallest one, 2^-9.
fn units(code: u8) -> u32 {
    let (e, f) = (u32::from(code >> 3 & 15), u32::from(code & 7));
    if e == 0 { f } else { (8 + f) << (e - 1) }
}

/// The size of an E2M3 number in units of its smallest one, 2^-3: 0 to 60.
fn six_bit_units(code: u8) -> u32 {
    let (e, f) = (u32::from(code >> 3 & 3), u32::from(code & 7));
    if e == 0 { f } else { (8 + f) << (e - 1) }
}

/// What becomes of every E4M3 number (without its sign) whose smallest unit is `2^-shift` of an E2M3 one.
struct SixBits {
    step: f64,
    codes: [u8; 0x7F],
    /// Squared, in units of the E4M3 number.
    errors: [f64; 0x7F],
}

/// The smallest shift; with the next ones they reach from the smallest to the largest E4M3 number.
const FIRST_SHIFT: i32 = -7;

static SIX_BITS: LazyLock<Vec<SixBits>> = LazyLock::new(|| {
    let at_shift = |shift: i32| {
        let step = 2f64.powi(shift);
        let code = |size: u32| {
            // The codes count on through the steps of 1, 2 and 4.
            let x = match f64::from(size) / step {
                x if x <= 16.0 => x,
                x if x <= 32.0 => 16.0 + (x - 16.0) / 2.0,
                x => 24.0 + (x - 32.0) / 4.0,
            };
            x.round_ties_even().min(31.0) as u8
        };
        let codes = std::array::from_fn(|c| code(units(c as u8)));
        let off = |c: usize| f64::from(units(c as u8)) - f64::from(six_bit_units(codes[c])) * step;
        SixBits {
            step,
            codes,
            errors: std::array::from_fn(|c| off(c).powi(2)),
        }
    };
    (FIRST_SHIFT..=12).map(at_shift).collect()
});

/// E4M3 codes with a power of two as the scale of every row and 32 columns, or E2M3 ones, a byte each.
pub(crate) struct Fp8Matrix {
    codes: Vec<u8>,
    exponents: Vec<u8>,
    cols: usize,
    six_bits: bool,
}

impl Fp8Matrix {
    pub(crate) fn new(
        codes: Vec<u8>,
        exponents: Vec<u8>,
        [rows, cols]: [usize; 2],
    ) -> Result<Self> {
        ensure!(
            cols.is_multiple_of(SCALE_COLS)
                && codes.len() == rows * cols
                && exponents.len() * SCALE_COLS == codes.len(),
            "{} codes and {} scales for {rows} x {cols}",
            codes.len(),
            exponents.len()
        );
        Ok(Self {
            codes,
            exponents,
            cols,
            six_bits: false,
        })
    }

    /// An E4M3 matrix in E2M3, and which part of its sum of squares the rounding costs. Every row and 32 columns get the
    /// scale that leaves the smallest error.
    pub(crate) fn in_six_bits(&self) -> Result<(Self, f64)> {
        let (mut codes, mut exponents) = (self.codes.clone(), self.exponents.clone());
        let squares: [f64; 0x7F] = std::array::from_fn(|c| f64::from(units(c as u8)).powi(2));
        let (mut lost, mut all) = (0.0, 0.0);
        ensure!(
            codes.iter().all(|c| c & 0x7F != 0x7F),
            "there are FP8 codes that are not a number"
        );
        for (block, exponent) in codes.chunks_mut(SCALE_COLS).zip(&mut exponents) {
            let most = block.iter().map(|c| c & 0x7F).max().unwrap_or(0);
            if most == 0 {
                *exponent = *SIX_BIT_EXPONENTS.start();
                block.iter_mut().for_each(|c| *c = (*c & 0x80) >> 2);
                continue;
            }
            // The smallest shift at which the largest number loses at most half a step, or one less.
            let fits = SIX_BITS.partition_point(|s| f64::from(units(most)) > 62.0 * s.step);
            let fits = fits.clamp(1, SIX_BITS.len() - 1);
            let error = |at: usize| -> f64 {
                let errors = &SIX_BITS[at].errors;
                block.iter().map(|c| errors[usize::from(c & 0x7F)]).sum()
            };
            let (coarse, fine) = (error(fits), error(fits - 1));
            let (at, off) = if fine < coarse {
                (fits - 1, fine)
            } else {
                (fits, coarse)
            };
            let unit = f64::from(power_of_two(*exponent)).powi(2);
            let sizes = block.iter().map(|c| squares[usize::from(c & 0x7F)]);
            lost += off * unit;
            all += sizes.sum::<f64>() * unit;
            // 2^-9 per unit before, 2^-3 now.
            let moved = i32::from(*exponent) + at as i32 + FIRST_SHIFT - 6;
            *exponent = u8::try_from(moved)
                .ok()
                .filter(|e| SIX_BIT_EXPONENTS.contains(e))
                .with_context(|| {
                    format!(
                        "a scale of 2^{} is outside of what the FP6 kernels take",
                        moved - 127
                    )
                })?;
            for code in block {
                *code = (*code & 0x80) >> 2 | SIX_BITS[at].codes[usize::from(*code & 0x7F)];
            }
        }
        let six = Self {
            codes,
            exponents,
            cols: self.cols,
            six_bits: true,
        };
        Ok((six, if all > 0.0 { lost / all } else { 0.0 }))
    }

    pub(crate) fn shape(&self) -> [usize; 2] {
        [self.codes.len() / self.cols.max(1), self.cols]
    }

    /// What a pack calls the type and the layout of its tiles.
    pub(crate) fn names(&self) -> (&'static str, &'static str) {
        if self.six_bits {
            ("uint8", "fp6_tiles")
        } else {
            ("fp8_e4m3", "fp8_tiles")
        }
    }

    /// Two matrices whose sum is `values`, exact for BF16 numbers down to 2^-13 of the largest one next to them.
    pub(crate) fn planes(values: &[f32], cols: usize) -> Result<[Self; 2]> {
        ensure!(
            cols.is_multiple_of(SCALE_COLS) && values.len().is_multiple_of(cols.max(1)),
            "{} values in rows of {cols}",
            values.len()
        );
        let mut rest = values.to_vec();
        let planes = [
            Self::closest(&mut rest, cols)?,
            Self::closest(&mut rest, cols)?,
        ];
        for (left, block) in rest.chunks(SCALE_COLS).zip(values.chunks(SCALE_COLS)) {
            let (left, most) = (largest(left), largest(block));
            ensure!(
                left <= most * 2f32.powi(-20),
                "two FP8 planes leave {left} of values up to {most}"
            );
        }
        Ok(planes)
    }

    /// The closest matrix to `values`, which keep what it leaves over.
    fn closest(values: &mut [f32], cols: usize) -> Result<Self> {
        let (mut codes, mut exponents) = (Vec::with_capacity(values.len()), Vec::new());
        for block in values.chunks_mut(SCALE_COLS) {
            let most = largest(block);
            let exponent = EXPONENTS
                .into_iter()
                .find(|&e| most <= LARGEST_CODE * power_of_two(e));
            let exponent = exponent.ok_or_else(|| {
                anyhow::anyhow!("a value of {most} is too large for the FP8 kernels")
            })?;
            let scale = power_of_two(exponent);
            for v in block {
                let code = f32_to_fp8_e4m3(*v / scale);
                *v -= fp8_e4m3_to_f32(code) * scale;
                codes.push(code);
            }
            exponents.push(exponent);
        }
        Ok(Self {
            codes,
            exponents,
            cols,
            six_bits: false,
        })
    }

    /// The scale of the 32 columns from `col` on. Blocks of zeros take any scale.
    fn exponent(&self, row: usize, col: usize) -> Result<u8> {
        let at = row * self.cols + col;
        let exponent = self.exponents[at / SCALE_COLS];
        if self.six_bits || EXPONENTS.contains(&exponent) {
            return Ok(exponent);
        }
        let zeros = self.codes[at..at + SCALE_COLS]
            .iter()
            .all(|c| c & 0x7F == 0);
        ensure!(
            zeros,
            "row {row} has a scale of 2^{}, outside of what the FP8 kernels take",
            i32::from(exponent) - 127
        );
        Ok(*EXPONENTS.start())
    }

    /// The codes of a tile's columns in one row, as they go into a file.
    fn write_codes(&self, row: usize, col: usize, out: &mut Vec<u8>) {
        let at = row * self.cols + col;
        let codes = &self.codes[at..at + TILE_COLS];
        if !self.six_bits {
            return out.extend_from_slice(codes);
        }
        for four in codes.as_chunks::<4>().0 {
            let bits = four
                .iter()
                .rev()
                .fold(0u32, |bits, &c| bits << 6 | u32::from(c));
            out.extend_from_slice(&bits.to_le_bytes()[..3]);
        }
    }
}

fn largest(values: &[f32]) -> f32 {
    values.iter().fold(0.0, |most, v| v.abs().max(most))
}

/// Cuts some columns of a matrix into tiles. `pick(i)` names the matrix and the row of it that become row `i`. All of
/// them must have the same kind of codes.
pub(crate) fn tiles<'a>(
    rows: usize,
    columns: Range<usize>,
    pick: impl Fn(usize) -> (&'a Fp8Matrix, usize),
) -> Result<Vec<u8>> {
    ensure!(
        rows.is_multiple_of(TILE_ROWS)
            && columns.len().is_multiple_of(TILE_COLS)
            && columns.start.is_multiple_of(SCALE_COLS),
        "{rows} rows with the columns {columns:?} do not make whole tiles"
    );
    let mut out = Vec::with_capacity(rows * columns.len() / SCALE_COLS * (SCALE_COLS + 1));
    for first in (0..rows).step_by(TILE_ROWS) {
        let from: [_; TILE_ROWS] = std::array::from_fn(|r| pick(first + r));
        for col in columns.clone().step_by(TILE_COLS) {
            for &(m, row) in &from {
                m.write_codes(row, col, &mut out);
            }
            for &(m, row) in &from {
                out.push(m.exponent(row, col)?);
                out.push(m.exponent(row, col + SCALE_COLS)?);
            }
        }
    }
    Ok(out)
}

/// Where row `i` of tiles that hold 16 rows of `a` over the same 16 rows of `b` comes from.
pub(crate) fn paired([a, b]: [&Fp8Matrix; 2], first: usize, i: usize) -> (&Fp8Matrix, usize) {
    const HALF: usize = TILE_ROWS / 2;
    let (tile, row) = (i / TILE_ROWS, i % TILE_ROWS);
    (
        if row < HALF { a } else { b },
        first + tile * HALF + row % HALF,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A BF16 number with every mantissa and exponents over 13 powers of two.
    fn bf16(i: usize) -> f32 {
        let bits = (0x3C00 + (i * 37 % (13 * 128)) as u32) << 16;
        f32::from_bits(bits) * if i.is_multiple_of(3) { -1.0 } else { 1.0 }
    }

    #[test]
    fn two_planes_hold_bf16_numbers_exactly() -> Result<()> {
        let values: Vec<f32> = (0..32 * 128).map(bf16).collect();
        let [high, low] = Fp8Matrix::planes(&values, 128)?;
        let at = |m: &Fp8Matrix, i: usize| {
            fp8_e4m3_to_f32(m.codes[i]) * power_of_two(m.exponents[i / SCALE_COLS])
        };
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(at(&high, i) + at(&low, i), v, "value {i}");
        }
        assert!(Fp8Matrix::planes(&[300.0; 32], 32).is_err());
        let zero = Fp8Matrix::planes(&[0.0; 32], 32)?;
        assert!(
            zero.iter()
                .all(|m| m.exponents == [97] && m.codes == [0; 32])
        );
        Ok(())
    }

    /// Every E2M3 number is an E4M3 one, and comes out as itself.
    #[test]
    fn six_bits_keep_what_they_can_say() -> Result<()> {
        // The codes 0..=31 are 0 to 60 units; 448 / 60 lies between 2^2 and 2^3.
        let as_fp8 = |code: u8, unit: f32| {
            f32_to_fp8_e4m3(six_bit_units(code) as f32 * unit) | (code & 0x20) << 2
        };
        for unit in [4.0, 1.0, 0.125] {
            let six: Vec<u8> = (0..64).map(|i| (i * 23 % 64) as u8).collect();
            let codes = six.iter().map(|&c| as_fp8(c, unit)).collect();
            let (m, lost) = Fp8Matrix::new(codes, vec![110, 120], [1, 64])?.in_six_bits()?;
            assert_eq!(lost, 0.0);
            for (i, (&got, &want)) in m.codes.iter().zip(&six).enumerate() {
                let scale = power_of_two(m.exponents[i / 32]) / power_of_two([110, 120][i / 32]);
                let value = |c: u8| six_bit_units(c) as f32;
                assert_eq!(value(got) * 0.125 * scale, value(want) * unit, "number {i}");
                assert_eq!(got & 0x20, want & 0x20, "sign {i}");
            }
        }
        Ok(())
    }

    #[test]
    fn six_bits_round_to_the_closest_number() -> Result<()> {
        let codes: Vec<u8> = (0..32 * 64)
            .map(|i| (i * 89 % 251 % 0x7F) as u8 | (i % 2 * 128) as u8)
            .collect();
        let before = Fp8Matrix::new(codes, vec![115; 64], [32, 64])?;
        let (after, lost) = before.in_six_bits()?;
        let (mut off_squares, mut squares) = (0.0, 0.0);
        assert_eq!(after.names(), ("uint8", "fp6_tiles"));
        for (block, &exponent) in after.exponents.iter().enumerate() {
            let step = power_of_two(exponent) * 0.125;
            for i in block * 32..(block + 1) * 32 {
                let was = fp8_e4m3_to_f32(before.codes[i] & 0x7F) * power_of_two(115);
                let six = after.codes[i] & 0x1F;
                let off = (six_bit_units(six) as f32 * step - was).abs();
                let nearest = (0..32)
                    .map(|c| (six_bit_units(c) as f32 * step - was).abs())
                    .fold(f32::MAX, f32::min);
                assert_eq!(off, nearest, "number {i}");
                off_squares += f64::from(off).powi(2);
                squares += f64::from(was).powi(2);
            }
        }
        assert!((lost * squares / off_squares - 1.0).abs() < 1e-6, "{lost}");
        // 32 rows of 48 bytes and the scales; four codes per three bytes, the first one in the lowest bits.
        let out = tiles(32, 0..64, |i| (&after, i))?;
        assert_eq!(out.len(), 1600);
        assert_eq!(out[1536..], after.exponents);
        for (i, &code) in after.codes.iter().enumerate() {
            let at = i / 4 * 3;
            let four = u32::from_le_bytes([out[at], out[at + 1], out[at + 2], 0]);
            assert_eq!((four >> (6 * (i % 4)) & 63) as u8, code, "code {i}");
        }
        Ok(())
    }

    #[test]
    fn six_bits_need_a_scale_that_the_kernels_take() -> Result<()> {
        let one = |code: u8, exponent: u8| {
            let mut codes = vec![0u8; 32];
            codes[3] = code;
            let (m, _) = Fp8Matrix::new(codes, vec![exponent], [1, 32])?.in_six_bits()?;
            anyhow::Ok(m)
        };
        // 448 is 56 units of 2^3.
        let m = one(0xFE, 120)?;
        assert_eq!((m.codes[3], m.exponents[0]), (0x20 | 30, 126));
        assert_eq!(one(0x80, 0)?.exponents, [99]);
        assert_eq!(one(0x7E, 122)?.exponents, [128]);
        assert!(one(0x7E, 123).is_err());
        assert!(one(0x7E, 92).is_err());
        assert!(one(0x7F, 110).is_err());
        Ok(())
    }

    #[test]
    fn zeros_may_have_any_scale_but_numbers_may_not() -> Result<()> {
        let mut codes = vec![0u8; 32 * 64];
        codes[40] = 0x80;
        let far = |codes: &[u8]| {
            let m = Fp8Matrix::new(codes.to_vec(), vec![10; 64], [32, 64])?;
            tiles(32, 0..64, |i| (&m, i))
        };
        let out = far(&codes)?;
        assert_eq!((out.len(), &out[2048..]), (2112, &[97u8; 64][..]));
        codes[40] = 0x81;
        assert!(far(&codes).is_err());
        Ok(())
    }
}
