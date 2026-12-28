// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Safe wrappers for FP8 and FP6 matrices in tiles: any number of them, each with an
// input of its own, in one launch (`onecat_gemm_fp8_tiles`), for long steps also in whole numbers
// (`onecat_gemm_fp8_tiles_int8`).

use std::sync::{Mutex, MutexGuard, PoisonError};

use anyhow::{Context, Result, ensure};
use r80_sys::ffi::{
    ONECAT_FP6_TILE_BYTES, ONECAT_FP8_TILE_BYTES, ONECAT_FP8_TILE_COLS, ONECAT_FP8_TILE_ROWS,
    ONECAT_FP8_TILES_MAX_PARTS, OnecatDtype, OnecatFp8TilesCode, OnecatFp8TilesInt8Part,
    OnecatFp8TilesOp, OnecatFp8TilesPart, OnecatGemmFp8TilesDesc, OnecatGemmFp8TilesInt8Desc,
    OnecatStream,
};
use r80_sys::{DeviceBuffer, Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

/// A matrix whose tiles are in the order of this card. For pairs of rows it has twice as many rows as
/// outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8Tiles {
    tiles: DevicePtr,
    /// One FP32 number per 32 rows and 32 columns, for tiles that are codes alone. Otherwise null.
    scales: DevicePtr,
    rows: i32,
    cols: i32,
    code: OnecatFp8TilesCode,
}

impl Fp8Tiles {
    /// Bytes of a matrix, or `None` for a shape that does not consist of whole tiles.
    #[must_use]
    pub fn bytes(rows: usize, cols: usize, code: OnecatFp8TilesCode) -> Option<usize> {
        let whole = rows > 0
            && cols > 0
            && rows.is_multiple_of(ONECAT_FP8_TILE_ROWS)
            && cols.is_multiple_of(ONECAT_FP8_TILE_COLS);
        let tile = match code {
            OnecatFp8TilesCode::ONECAT_FP8_TILES_E4M3 => ONECAT_FP8_TILE_BYTES,
            OnecatFp8TilesCode::ONECAT_FP8_TILES_E2M3 => ONECAT_FP6_TILE_BYTES,
            OnecatFp8TilesCode::ONECAT_FP8_TILES_E4M3_BLOCK32 => {
                ONECAT_FP8_TILE_ROWS * ONECAT_FP8_TILE_COLS
            }
        };
        whole.then(|| rows / ONECAT_FP8_TILE_ROWS * (cols / ONECAT_FP8_TILE_COLS) * tile)
    }

    /// Puts a matrix as it is in a file into the order of this card, in place. Only once: a second
    /// time would scramble it.
    pub fn prepare(
        tiles: DeviceMutPtr,
        [rows, cols]: [usize; 2],
        code: OnecatFp8TilesCode,
        stream: OnecatStream,
    ) -> Result<Self> {
        ensure!(
            Self::bytes(rows, cols, code).is_some(),
            "{rows} x {cols} does not consist of whole tiles"
        );
        let (rows, cols) = (i32::try_from(rows)?, i32::try_from(cols)?);
        // SAFETY: the caller hands over the memory of the matrix, `bytes` long.
        check(unsafe {
            ffi::onecat_gemm_fp8_tiles_prepare(tiles.as_mut_ptr(), rows, cols, code, stream)
        })?;
        Ok(Self {
            tiles: tiles.into(),
            scales: DevicePtr::null(),
            rows,
            cols,
            code,
        })
    }

    /// Writes the codes of a matrix with one scale per 32 rows and 32 columns, which lie row by row,
    /// to another place as tiles in the order of this card. SM80 only.
    pub fn order_rows(
        codes: DevicePtr,
        tiles: DeviceMutPtr,
        [rows, cols]: [i32; 2],
        stream: OnecatStream,
    ) -> Result<()> {
        // SAFETY: the caller hands over both places, `rows * cols` bytes each.
        check(unsafe {
            ffi::onecat_gemm_fp8_tiles_from_rows(
                codes.as_ptr(),
                tiles.as_mut_ptr(),
                rows,
                cols,
                stream,
            )
        })?;
        Ok(())
    }

    /// What `order_rows` has made, with the FP32 scales `[rows / 32, cols / 32]` of the matrix. `None`
    /// for a shape that does not consist of whole tiles.
    #[must_use]
    pub fn with_block_scales(
        tiles: DevicePtr,
        scales: DevicePtr,
        [rows, cols]: [i32; 2],
    ) -> Option<Self> {
        let code = OnecatFp8TilesCode::ONECAT_FP8_TILES_E4M3_BLOCK32;
        let [n, k] = [rows, cols].map(|x| usize::try_from(x).unwrap_or(0));
        Self::bytes(n, k, code).map(|_| Self {
            tiles,
            scales,
            rows,
            cols,
            code,
        })
    }

    /// Whole tiles of its rows as a matrix of their own.
    pub fn some_rows(&self, first: i32, rows: i32) -> Result<Self> {
        ensure!(
            first >= 0 && first % 32 == 0 && first + rows <= self.rows,
            "rows {first} to {} of {}",
            first + rows,
            self.rows
        );
        let cols = self.cols as usize;
        let above = |rows: i32| Self::bytes(rows as usize, cols, self.code);
        ensure!(above(rows).is_some(), "{rows} rows are not whole tiles");
        let mut part = Self { rows, ..*self };
        if let Some(bytes) = above(first) {
            part.tiles = self.tiles.byte_add(bytes);
            if !self.scales.is_null() {
                let blocks = first as usize / 32 * (cols / 32);
                part.scales = self.scales.byte_add(blocks * size_of::<f32>());
            }
        }
        Ok(part)
    }

    #[inline]
    pub fn rows(&self) -> i32 {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> i32 {
        self.cols
    }
}

/// Collects products for one launch. None of them may read what another one writes. Matrices with
/// block scales take at most 256 tokens and go with each other only.
#[derive(Debug, Clone, Copy)]
pub struct Fp8TilesLaunch {
    desc: OnecatGemmFp8TilesDesc,
}

impl Fp8TilesLaunch {
    #[must_use]
    pub fn new(tokens: i32) -> Self {
        Self {
            desc: OnecatGemmFp8TilesDesc {
                m: tokens,
                ..Default::default()
            },
        }
    }

    /// `output = input * matrix`, FP16.
    pub fn plain(self, matrix: &Fp8Tiles, input: DevicePtr, output: DeviceMutPtr) -> Result<Self> {
        self.part(matrix, input, output, OnecatFp8TilesPart::default())
    }

    /// The same with rows of `input` and `output` that lie this many numbers apart. Those of the input
    /// take whole 16 bytes.
    pub fn plain_strided(
        self,
        matrix: &Fp8Tiles,
        input: DevicePtr,
        output: DeviceMutPtr,
        [input_stride, output_stride]: [i32; 2],
    ) -> Result<Self> {
        let part = OnecatFp8TilesPart {
            input_stride: input_stride.into(),
            output_stride: output_stride.into(),
            ..Default::default()
        };
        self.part(matrix, input, output, part)
    }

    /// The same with an output in FP32.
    pub fn plain_fp32(
        self,
        matrix: &Fp8Tiles,
        input: DevicePtr,
        output: DeviceMutPtr,
    ) -> Result<Self> {
        let part = OnecatFp8TilesPart {
            out_dtype: OnecatDtype::ONECAT_DTYPE_FP32,
            ..Default::default()
        };
        self.part(matrix, input, output, part)
    }

    /// `output += input * matrix`, FP16.
    pub fn onto(self, matrix: &Fp8Tiles, input: DevicePtr, output: DeviceMutPtr) -> Result<Self> {
        let part = OnecatFp8TilesPart {
            add_to_output: 1,
            ..Default::default()
        };
        self.part(matrix, input, output, part)
    }

    /// `output = silu(input * gate) * (input * up)`, FP16. The tiles hold 16 rows of each.
    pub fn swiglu(self, matrix: &Fp8Tiles, input: DevicePtr, output: DeviceMutPtr) -> Result<Self> {
        let part = OnecatFp8TilesPart {
            op: OnecatFp8TilesOp::ONECAT_FP8_TILES_SWIGLU,
            ..Default::default()
        };
        self.part(matrix, input, output, part)
    }

    /// `output = input * (first + second)`. The tiles hold 16 rows of each.
    pub fn pair_sum(
        self,
        matrix: &Fp8Tiles,
        input: DevicePtr,
        output: DeviceMutPtr,
        out_dtype: OnecatDtype,
    ) -> Result<Self> {
        let part = OnecatFp8TilesPart {
            op: OnecatFp8TilesOp::ONECAT_FP8_TILES_PAIR_SUM,
            out_dtype,
            ..Default::default()
        };
        self.part(matrix, input, output, part)
    }

    fn part(
        mut self,
        matrix: &Fp8Tiles,
        input: DevicePtr,
        output: DeviceMutPtr,
        how: OnecatFp8TilesPart,
    ) -> Result<Self> {
        let at = self.desc.num_parts as usize;
        ensure!(
            at < ONECAT_FP8_TILES_MAX_PARTS,
            "more than {ONECAT_FP8_TILES_MAX_PARTS} matrices in one launch"
        );
        self.desc.parts[at] = OnecatFp8TilesPart {
            input: input.as_ptr(),
            tiles: matrix.tiles.as_ptr(),
            output: output.as_mut_ptr(),
            n: matrix.rows,
            k: matrix.cols,
            code: matrix.code,
            scales: matrix.scales.as_ptr(),
            ..how
        };
        self.desc.num_parts += 1;
        Ok(self)
    }

    pub fn run(&self, stream: OnecatStream) -> Result<()> {
        // SAFETY: the descriptor outlives the call, the card's memory belongs to the caller.
        check(unsafe { ffi::onecat_gemm_fp8_tiles(&self.desc, stream) })?;
        Ok(())
    }

    /// The matrices in six bits and those in eight, which only `run` can multiply.
    fn by_code(&self) -> [Self; 2] {
        [true, false].map(|six_bits| {
            let mut launch = Self::new(self.desc.m);
            let parts = &self.desc.parts[..self.desc.num_parts as usize];
            let is_six = |p: &&OnecatFp8TilesPart| {
                (p.code == OnecatFp8TilesCode::ONECAT_FP8_TILES_E2M3) == six_bits
            };
            for (at, part) in parts.iter().filter(is_six).enumerate() {
                launch.desc.parts[at] = *part;
                launch.desc.num_parts += 1;
            }
            launch
        })
    }

    /// The same with the six-bit matrices in whole numbers: about twice as fast for some hundred
    /// tokens or more. Their input is rounded to INT8, with a unit for every token and `columns`
    /// columns. The other matrices go through `run`.
    pub fn run_in_int8(
        &self,
        room: &WholeNumbers,
        columns: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let [six, others] = self.by_code();
        if others.desc.num_parts > 0 {
            others.run(stream)?;
        }
        if six.desc.num_parts == 0 {
            return Ok(());
        }
        let mut kept = room.kept();
        let desc = kept.place(&six.desc, room, columns)?;
        // SAFETY: as above, and `place` stays inside the room.
        let done = check(unsafe { ffi::onecat_gemm_fp8_tiles_int8(&desc, stream) });
        if done.is_err() {
            kept.clear();
        }
        Ok(done?)
    }
}

/// Room on the card for matrices and the input of a launch as whole numbers. A matrix stays until the
/// next `clear`: whoever needs it again finds it unpacked. All launches with one room must run one
/// after the other.
pub struct WholeNumbers {
    room: DeviceBuffer,
    /// Bytes for matrices. The input lies behind them.
    matrices: usize,
    kept: Mutex<Kept>,
}

impl WholeNumbers {
    /// Bytes of a matrix, and of `tokens` rows of its input. `None` for cards and matrices without
    /// this kind of launch.
    #[must_use]
    pub fn bytes(matrix: &Fp8Tiles, tokens: i32, columns: i32) -> Option<[usize; 2]> {
        let six = matrix.code == OnecatFp8TilesCode::ONECAT_FP8_TILES_E2M3;
        six.then(|| sizes([matrix.rows, matrix.cols], tokens, columns).ok())?
    }

    pub fn new(sess: &Session, [matrices, input]: [usize; 2]) -> Result<Self> {
        let matrices = matrices.next_multiple_of(256);
        Ok(Self {
            room: sess.alloc_buffer(matrices + input)?,
            matrices,
            kept: Mutex::default(),
        })
    }

    /// Forgets the matrices: the next ones lie in their place.
    pub fn clear(&self) {
        self.kept().clear();
    }

    fn kept(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn sizes([rows, cols]: [i32; 2], tokens: i32, columns: i32) -> Result<[usize; 2]> {
    let (mut weights, mut codes) = (0, 0);
    // SAFETY: writes two numbers, touches no card.
    check(unsafe {
        ffi::onecat_gemm_fp8_tiles_int8_bytes(rows, cols, tokens, columns, &mut weights, &mut codes)
    })?;
    Ok([weights, codes])
}

/// The matrices that lie in a room, and where.
#[derive(Debug, Default)]
struct Kept {
    at: Vec<(DevicePtr, usize)>,
    used: usize,
}

impl Kept {
    fn clear(&mut self) {
        self.at.clear();
        self.used = 0;
    }

    /// Where a matrix lies or can lie, and whether it is there already.
    fn find(&mut self, tiles: DevicePtr, bytes: usize, room: usize) -> Result<(usize, bool)> {
        if let Some(&(_, at)) = self.at.iter().find(|(t, _)| *t == tiles) {
            return Ok((at, true));
        }
        let at = self.used;
        let end = (at + bytes).next_multiple_of(256);
        ensure!(
            end <= room,
            "no room for {bytes} bytes of a matrix: {at} of {room} are taken"
        );
        self.at.push((tiles, at));
        self.used = end;
        Ok((at, false))
    }

    fn place(
        &mut self,
        base: &OnecatGemmFp8TilesDesc,
        room: &WholeNumbers,
        columns: i32,
    ) -> Result<OnecatGemmFp8TilesInt8Desc> {
        let mut desc = OnecatGemmFp8TilesInt8Desc {
            base: *base,
            ..Default::default()
        };
        let pointer = |at: usize| DeviceMutPtr::from_buf_offset(&room.room, at).as_mut_ptr();
        let mut end = room.matrices;
        for (i, part) in base.parts[..base.num_parts as usize].iter().enumerate() {
            let [weights, codes] = sizes([part.n, part.k], base.m, columns)
                .with_context(|| format!("matrix {i} in whole numbers"))?;
            let tiles = DevicePtr::from_raw(part.tiles);
            let (at, ready) = self.find(tiles, weights, room.matrices)?;
            // Matrices with the same input share its numbers.
            let earlier = base.parts[..i]
                .iter()
                .position(|p| p.input == part.input && p.k == part.k);
            let input = match earlier {
                Some(j) => desc.parts[j].codes,
                None => {
                    let at = end;
                    end = (at + codes).next_multiple_of(256);
                    ensure!(
                        at + codes <= room.room.len(),
                        "no room for {codes} bytes of input"
                    );
                    pointer(at)
                }
            };
            desc.parts[i] = OnecatFp8TilesInt8Part {
                weights: pointer(at),
                codes: input,
                weights_ready: ready.into(),
                input_columns: columns,
            };
        }
        Ok(desc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const E4M3: OnecatFp8TilesCode = OnecatFp8TilesCode::ONECAT_FP8_TILES_E4M3;
    const E2M3: OnecatFp8TilesCode = OnecatFp8TilesCode::ONECAT_FP8_TILES_E2M3;

    fn matrix(rows: i32, cols: i32) -> Fp8Tiles {
        Fp8Tiles {
            tiles: DevicePtr::from_raw_u64(0x1000),
            scales: DevicePtr::null(),
            rows,
            cols,
            code: E4M3,
        }
    }

    #[test]
    fn a_tile_carries_two_scales_per_row() {
        let numbers = 2048 * 6144;
        assert_eq!(Fp8Tiles::bytes(2048, 6144, E4M3), Some(numbers / 32 * 33));
        assert_eq!(Fp8Tiles::bytes(2048, 6144, E2M3), Some(numbers / 32 * 25));
        assert_eq!(Fp8Tiles::bytes(48, 6144, E4M3), None);
        assert_eq!(Fp8Tiles::bytes(64, 32, E2M3), None);
        assert_eq!(Fp8Tiles::bytes(0, 64, E4M3), None);
    }

    /// DeepSeek's output projection: three groups of 1,024 rows, each with an input of its own.
    #[test]
    fn groups_of_rows_find_their_codes_and_scales() -> Result<()> {
        let [tiles, scales] = [0x10_0000, 0x9000].map(DevicePtr::from_raw_u64);
        let all = Fp8Tiles::with_block_scales(tiles, scales, [3072, 4096]);
        let all = all.context("3072 x 4096 are whole tiles")?;
        let (a, b) = (
            DevicePtr::from_raw_u64(0x10),
            DeviceMutPtr::from_raw_u64(0x20),
        );
        let mut launch = Fp8TilesLaunch::new(6);
        for g in 0..3 {
            launch = launch.plain_strided(&all.some_rows(g * 1024, 1024)?, a, b, [4096, 3072])?;
        }
        let desc = launch.desc;
        for (g, part) in desc.parts[..3].iter().enumerate() {
            assert_eq!(part.tiles as usize, 0x10_0000 + g * 1024 * 4096);
            assert_eq!(part.scales as usize, 0x9000 + g * 32 * 128 * 4);
            assert_eq!((part.n, part.k), (1024, 4096));
            assert_eq!((part.input_stride, part.output_stride), (4096, 3072));
        }
        assert!(all.some_rows(16, 1024).is_err());
        assert!(all.some_rows(2048, 1040).is_err());
        assert!(all.some_rows(2048, 2048).is_err());
        assert_eq!(all.some_rows(0, 3072)?, all);
        assert!(Fp8Tiles::with_block_scales(tiles, scales, [48, 64]).is_none());
        assert!(Fp8Tiles::with_block_scales(tiles, scales, [-32, 64]).is_none());
        // A tile that carries its scales is 2,112 bytes long.
        assert_eq!(
            matrix(64, 128).some_rows(32, 32)?.tiles,
            DevicePtr::from_raw_u64(0x1000 + 2 * 2112)
        );
        Ok(())
    }

    #[test]
    fn matrices_stay_in_their_room_until_it_is_cleared() -> Result<()> {
        let [a, b, c] = [0x1000, 0x2000, 0x3000].map(DevicePtr::from_raw_u64);
        let mut kept = Kept::default();
        assert_eq!(kept.find(a, 1000, 4096)?, (0, false));
        assert_eq!(kept.find(b, 3000, 4096)?, (1024, false));
        assert_eq!(kept.find(a, 1000, 4096)?, (0, true));
        assert!(kept.find(c, 1, 4096).is_err());
        kept.clear();
        assert_eq!(kept.find(b, 3000, 4096)?, (0, false));
        Ok(())
    }

    #[test]
    fn products_line_up_in_one_launch() -> Result<()> {
        let (a, b) = (
            DevicePtr::from_raw_u64(0x10),
            DeviceMutPtr::from_raw_u64(0x20),
        );
        let six = Fp8Tiles {
            code: E2M3,
            ..matrix(2048, 6144)
        };
        let mut launch = Fp8TilesLaunch::new(8)
            .plain(&six, a, b)?
            .swiglu(&matrix(1280, 6144), a, b)?
            .pair_sum(&matrix(512, 6144), a, b, OnecatDtype::ONECAT_DTYPE_FP32)?
            .onto(&matrix(6144, 640), a, b)?;
        let desc = launch.desc;
        assert_eq!((desc.num_parts, desc.m), (4, 8));
        assert_eq!((desc.parts[1].n, desc.parts[1].k), (1280, 6144));
        assert_eq!(desc.parts[1].op, OnecatFp8TilesOp::ONECAT_FP8_TILES_SWIGLU);
        assert_eq!([0, 1].map(|i| desc.parts[i].code), [E2M3, E4M3]);
        assert_eq!(desc.parts[2].out_dtype, OnecatDtype::ONECAT_DTYPE_FP32);
        assert_eq!(desc.parts.map(|p| p.add_to_output), [0, 0, 0, 1, 0, 0]);
        let [in_six, others] = launch.by_code().map(|l| l.desc);
        assert_eq!(
            (in_six.num_parts, in_six.m, in_six.parts[0].n),
            (1, 8, 2048)
        );
        assert_eq!((others.num_parts, others.m), (3, 8));
        assert_eq!([0, 1, 2].map(|i| others.parts[i].n), [1280, 512, 6144]);
        assert_eq!(others.parts[2].add_to_output, 1);
        for _ in 4..ONECAT_FP8_TILES_MAX_PARTS {
            launch = launch.plain(&matrix(32, 64), a, b)?;
        }
        assert!(launch.plain(&matrix(32, 64), a, b).is_err());
        Ok(())
    }
}
