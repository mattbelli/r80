// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Bicubic scaling of 8-bit pictures with exactly the bytes that `torchvision` makes.

//! Image processors of recent models scale pictures with `torchvision`, which works like Pillow: every row first, then
//! every column, with whole numbers in between. The kernel is as wide as the pixels it makes one of, so fine patterns
//! do not turn into false ones when a picture shrinks.

use anyhow::{Result, ensure};

use crate::preprocess::RgbImage;

const COLOURS: usize = 3;
/// Pixels to each side that the kernel reads, if a picture grows.
const REACH: f64 = 2.0;
/// Weights are 16-bit numbers with up to this many places behind the point.
const MOST_PLACES: u32 = 22;
const THREADS: usize = 8;
/// Bytes that are worth a thread of their own.
const WORTH_A_THREAD: usize = 1 << 18;

/// Which old pixels every new pixel of an axis is made of.
struct Taps {
    /// The first old pixel and how many follow, itself included.
    spans: Vec<(usize, usize)>,
    /// `width` numbers for each new pixel.
    weights: Vec<i16>,
    width: usize,
    /// Places behind the point.
    places: u32,
}

fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

impl Taps {
    fn new(old: usize, new: usize) -> Self {
        let scale = old as f64 / new as f64;
        let (reach, shrink) = (
            REACH * scale.max(1.0),
            if scale >= 1.0 { 1.0 / scale } else { 1.0 },
        );
        let width = reach.ceil() as usize * 2 + 1;
        let mut exact = vec![0.0; new * width];
        let spans: Vec<(usize, usize)> = exact
            .chunks_exact_mut(width)
            .enumerate()
            .map(|(i, weights)| {
                let center = (i as f64 + 0.5) * scale;
                let first = (center - reach + 0.5).max(0.0) as usize;
                let end = ((center + reach + 0.5) as usize).min(old);
                let weights = &mut weights[..end - first];
                for (j, w) in weights.iter_mut().enumerate() {
                    *w = cubic(((first + j) as f64 - center + 0.5) * shrink);
                }
                let sum: f64 = weights.iter().sum();
                if sum != 0.0 {
                    weights.iter_mut().for_each(|w| *w /= sum);
                }
                (first, end - first)
            })
            .collect();
        let largest = exact.iter().copied().fold(0.0, f64::max);
        let whole = |w: f64, places: u32| {
            let scaled = w * f64::from(1u32 << places);
            (if scaled < 0.0 {
                scaled - 0.5
            } else {
                scaled + 0.5
            }) as i32
        };
        let too_many = |&places: &u32| whole(largest, places + 1) >= 1 << 15;
        let places = (0..MOST_PLACES).find(too_many).unwrap_or(MOST_PLACES);
        Self {
            spans,
            weights: exact.iter().map(|&w| whole(w, places) as i16).collect(),
            width,
            places,
        }
    }

    /// The first old pixel of new pixel `i`, and the weights from there on.
    fn of(&self, i: usize) -> (usize, &[i16]) {
        let (first, count) = self.spans[i];
        (first, &self.weights[i * self.width..][..count])
    }

    fn round(&self, sum: i32) -> u8 {
        (sum >> self.places).clamp(0, 255) as u8
    }

    fn half(&self) -> i32 {
        1 << (self.places - 1)
    }
}

/// Makes every row of `out`, on several threads if it is worth it.
fn each_row(out: &mut [u8], row: usize, make: impl Fn(usize, &mut [u8]) + Sync) {
    let threads = (out.len() / WORTH_A_THREAD).clamp(1, THREADS);
    let rows = (out.len() / row).div_ceil(threads);
    std::thread::scope(|scope| {
        for (part, out) in out.chunks_mut(rows * row).enumerate() {
            let make = &make;
            scope.spawn(move || {
                for (i, out) in out.chunks_exact_mut(row).enumerate() {
                    make(part * rows + i, out);
                }
            });
        }
    });
}

fn scale_rows(data: &[u8], old: usize, new: usize) -> Vec<u8> {
    let taps = Taps::new(old, new);
    let mut out = vec![0; data.len() / old * new];
    each_row(&mut out, new * COLOURS, |y, out| {
        let row = &data[y * old * COLOURS..][..old * COLOURS];
        for (x, out) in out.as_chunks_mut::<COLOURS>().0.iter_mut().enumerate() {
            let (first, weights) = taps.of(x);
            let mut sums = [taps.half(); COLOURS];
            let pixels = row[first * COLOURS..].as_chunks::<COLOURS>().0;
            for (pixel, &w) in pixels.iter().zip(weights) {
                for (sum, &value) in sums.iter_mut().zip(pixel) {
                    *sum += i32::from(value) * i32::from(w);
                }
            }
            *out = sums.map(|sum| taps.round(sum));
        }
    });
    out
}

fn scale_columns(data: &[u8], row: usize, new: usize) -> Vec<u8> {
    let taps = Taps::new(data.len() / row, new);
    let mut out = vec![0; new * row];
    each_row(&mut out, row, |y, out| {
        let (first, weights) = taps.of(y);
        let mut sums = vec![taps.half(); row];
        for (line, &w) in data[first * row..].chunks_exact(row).zip(weights) {
            for (sum, &value) in sums.iter_mut().zip(line) {
                *sum += i32::from(value) * i32::from(w);
            }
        }
        for (out, sum) in out.iter_mut().zip(sums) {
            *out = taps.round(sum);
        }
    });
    out
}

/// The picture in another size, like `resize(..., BICUBIC, antialias=True)` of `torchvision` for 8-bit pictures.
pub fn scale_bicubic(picture: &RgbImage, height: usize, width: usize) -> Result<RgbImage> {
    ensure!(
        height > 0 && width > 0 && !picture.data.is_empty(),
        "cannot scale {} x {} pixels to {width} x {height}",
        picture.width,
        picture.height
    );
    let mut data = picture.data.clone();
    if width != picture.width {
        data = scale_rows(&data, picture.width, width);
    }
    if height != picture.height {
        data = scale_columns(&data, width * COLOURS, height);
    }
    RgbImage::new(width, height, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(height: usize, width: usize) -> Result<RgbImage> {
        let value = |i: usize| ((i * 97 + i / 5 * 31 + (i / 11).pow(2)) % 256) as u8;
        let data = (0..height * width * COLOURS).map(value).collect();
        RgbImage::new(width, height, data)
    }

    /// The numbers come from torchvision 0.29.2.
    #[test]
    fn the_bytes_are_those_of_torchvision() -> Result<()> {
        let both = scale_bicubic(&picture(5, 7)?, 4, 9)?;
        assert_eq!((both.width, both.height), (9, 4));
        assert_eq!(
            both.data[..27],
            [
                14, 127, 168, 42, 108, 62, 96, 137, 26, 130, 144, 81, 109, 24, 135, 169, 56, 116,
                99, 114, 157, 44, 138, 138, 78, 118, 40
            ]
        );
        assert_eq!(both.data[100..], [155, 68, 72, 182, 24, 130, 162, 68]);
        let smaller = scale_bicubic(&picture(9, 8)?, 3, 3)?;
        assert_eq!(
            smaller.data,
            [
                105, 128, 116, 113, 126, 111, 137, 118, 131, 133, 139, 111, 144, 107, 123, 115,
                145, 96, 156, 105, 145, 122, 133, 104, 114, 116, 127
            ]
        );
        let wider = scale_bicubic(&picture(3, 4)?, 3, 6)?;
        assert_eq!(wider.data[..9], [0, 95, 207, 13, 110, 103, 45, 144, 0]);
        let large = scale_bicubic(&picture(40, 64)?, 17, 23)?.data;
        let sum = |weight: fn(usize) -> usize| -> usize {
            let values = large.iter().enumerate();
            values.map(|(i, &v)| v as usize * weight(i)).sum()
        };
        assert_eq!((sum(|_| 1), sum(|i| i % 251 + 1)), (148_240, 17_894_006));
        Ok(())
    }

    #[test]
    fn threads_change_nothing() -> Result<()> {
        // Enough bytes for several threads, and rows that do not divide evenly.
        let whole = scale_bicubic(&picture(701, 640)?, 503, 901)?;
        let taps = Taps::new(701, 503);
        assert!(whole.data.len() / WORTH_A_THREAD > 2);
        assert_eq!(taps.spans.len(), 503);
        let rows = scale_rows(&picture(701, 640)?.data, 640, 901);
        for y in [0, 100, 251, 502] {
            let (first, weights) = taps.of(y);
            let x = 1234;
            let sum = weights
                .iter()
                .enumerate()
                .fold(taps.half(), |sum, (j, &w)| {
                    sum + i32::from(rows[(first + j) * 901 * 3 + x]) * i32::from(w)
                });
            assert_eq!(whole.data[y * 901 * 3 + x], taps.round(sum));
        }
        assert!(scale_bicubic(&whole, 0, 5).is_err());
        Ok(())
    }
}
