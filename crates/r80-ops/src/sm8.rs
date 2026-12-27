// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Safe SM8-G128 wrappers: many projections in one launch (`onecat_gemm_sm8_multi`)
// and an output head that returns only the best rows (`onecat_lm_head_sm8_topk`).

use std::ffi::c_void;

use anyhow::{Result, bail};
use r80_sys::ffi::{
    ONECAT_SM8_MAX_PARTS, ONECAT_SM8_MAX_SEGMENTS, OnecatDtype, OnecatGemmSm8MultiDesc,
    OnecatLmHeadScanCopyDesc, OnecatLmHeadScanTopkDesc, OnecatLmHeadSm8TopkDesc, OnecatSm8Part,
    OnecatSm8Segment, OnecatStream,
};
use r80_sys::{DeviceBuffer, Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

const SM8_MAX_PARTS_PER_SEGMENT: i32 = 4;

/// Epilogue applied to a whole output segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sm8Act {
    #[default]
    None,
    /// `max(limit * tanh(y / limit), 0)^2` with the launch-wide clamp limit.
    ClampedRelu2,
}

/// One `[n_pad, k]` SM8-G128 matrix. The `_lo` pair is the residual plane, null when absent.
#[derive(Debug, Clone, Copy)]
pub struct Sm8Matrix {
    pub weight: DevicePtr,
    pub scales: DevicePtr,
    pub weight_lo: DevicePtr,
    pub scales_lo: DevicePtr,
    pub n_pad: i32,
    pub k: i32,
}

impl Sm8Matrix {
    /// Drops the residual plane (draft LM head: half the bytes, 8-bit precision).
    #[must_use]
    pub fn first_plane(mut self) -> Self {
        (self.weight_lo, self.scales_lo) = (DevicePtr::null(), DevicePtr::null());
        self
    }

    /// 1 or 2: how many parts this matrix adds to a segment.
    #[inline]
    pub fn planes(&self) -> usize {
        1 + usize::from(!self.weight_lo.is_null())
    }

    /// `(weight, scales)` bytes of the 4-bit scan copy, or `None` when this shape has no scan.
    #[must_use]
    pub fn scan_bytes(&self) -> Option<(usize, usize)> {
        let (n, k) = (self.n_pad, self.k);
        let supported = (2048..=1 << 18).contains(&n)
            && n % 64 == 0
            && (128..=8192).contains(&k)
            && k % 128 == 0;
        supported.then(|| {
            let cells = n as usize * k as usize;
            (cells / 2, cells / 64)
        })
    }

    fn plane_ptrs(&self) -> ([*const c_void; 2], [*const c_void; 2]) {
        (
            [self.weight.as_ptr(), self.weight_lo.as_ptr()],
            [self.scales.as_ptr(), self.scales_lo.as_ptr()],
        )
    }
}

/// Collects output segments and their input parts, then runs them in one launch.
///
/// Call [`Sm8Multi::segment`] once per output, followed by one [`Sm8Multi::part`] per matrix whose
/// product is summed into that output.
#[derive(Debug, Clone, Copy)]
pub struct Sm8Multi {
    desc: OnecatGemmSm8MultiDesc,
    seg_n: i32,
}

impl Sm8Multi {
    #[must_use]
    pub fn new(num_tokens: i32, clamp_limit: f32) -> Self {
        Self {
            desc: OnecatGemmSm8MultiDesc {
                m: num_tokens,
                clamp_limit,
                ..Default::default()
            },
            seg_n: 0,
        }
    }

    /// Starts an output of `n` real columns; `stride == 0` means `n`.
    pub fn segment(
        mut self,
        output: DeviceMutPtr,
        stride: i32,
        n: i32,
        act: Sm8Act,
        out_dtype: OnecatDtype,
    ) -> Result<Self> {
        let idx = self.desc.num_segments as usize;
        if idx >= ONECAT_SM8_MAX_SEGMENTS {
            bail!("SM8 multi: more than {ONECAT_SM8_MAX_SEGMENTS} segments");
        }
        if n <= 0 || (stride != 0 && stride < n) {
            bail!("SM8 multi: invalid segment n={n} stride={stride}");
        }
        self.desc.segments[idx] = OnecatSm8Segment {
            output: output.as_mut_ptr(),
            output_stride: i64::from(stride),
            n,
            first_part: self.desc.num_parts,
            num_parts: 0,
            act: i32::from(act == Sm8Act::ClampedRelu2),
            out_dtype,
            reserved: 0,
        };
        self.desc.num_segments += 1;
        self.seg_n = n;
        Ok(self)
    }

    /// Adds `input @ matrix^T` to the current segment; `stride == 0` means `matrix.k`.
    pub fn part(mut self, input: DevicePtr, stride: i32, matrix: &Sm8Matrix) -> Result<Self> {
        let Some(seg_idx) = (self.desc.num_segments as usize).checked_sub(1) else {
            bail!("SM8 multi: part() before segment()");
        };
        if (self.seg_n + 63) / 64 * 64 != matrix.n_pad {
            bail!(
                "SM8 multi: segment n={} does not match matrix rows {}",
                self.seg_n,
                matrix.n_pad
            );
        }
        let planes = [
            (matrix.weight, matrix.scales),
            (matrix.weight_lo, matrix.scales_lo),
        ];
        for (weight, scales) in planes.into_iter().take(matrix.planes()) {
            let idx = self.desc.num_parts as usize;
            if idx >= ONECAT_SM8_MAX_PARTS
                || self.desc.segments[seg_idx].num_parts >= SM8_MAX_PARTS_PER_SEGMENT
            {
                bail!("SM8 multi: too many parts");
            }
            self.desc.parts[idx] = OnecatSm8Part {
                input: input.as_ptr(),
                weight: weight.as_ptr(),
                scales: scales.as_ptr(),
                input_stride: i64::from(stride),
                k: matrix.k,
                reserved: 0,
            };
            self.desc.num_parts += 1;
            self.desc.segments[seg_idx].num_parts += 1;
        }
        Ok(self)
    }

    #[must_use]
    pub fn desc(&self) -> &OnecatGemmSm8MultiDesc {
        &self.desc
    }

    pub fn run(&self, sess: &Session, stream: OnecatStream) -> Result<()> {
        gemm_sm8_multi(sess, &self.desc, stream)
    }
}

#[inline]
pub fn gemm_sm8_multi(
    sess: &Session,
    desc: &OnecatGemmSm8MultiDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_sm8_multi(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Writes the 4-bit scan copy of `head`; buffer sizes come from [`Sm8Matrix::scan_bytes`].
pub fn lm_head_sm8_scan_pack(
    head: &Sm8Matrix,
    out_weight: DeviceMutPtr,
    out_scales: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    let (weight, scales) = head.plane_ptrs();
    check(unsafe {
        ffi::onecat_lm_head_sm8_scan_pack(
            weight.as_ptr(),
            scales.as_ptr(),
            head.planes() as i32,
            out_weight.as_mut_ptr(),
            out_scales.as_mut_ptr(),
            head.n_pad,
            head.k,
            stream,
        )
    })?;
    Ok(())
}

pub fn lm_head_sm8_topk_workspace_bytes(head: &Sm8Matrix, max_rows: i32) -> Result<usize> {
    let mut bytes = 0usize;
    check(unsafe {
        ffi::onecat_lm_head_sm8_topk_workspace_bytes(max_rows, head.n_pad, head.k, &mut bytes)
    })?;
    Ok(bytes)
}

/// Best `top_k` output rows per token: a 4-bit scan over every row, then exact scores from the
/// SM8 planes. Row ids get `id_offset` added; rows at or past `valid_rows` never win.
#[derive(Debug, Clone, Copy)]
pub struct Sm8HeadTopk {
    pub head: Sm8Matrix,
    pub scan_weight: DevicePtr,
    pub scan_scales: DevicePtr,
    pub top_k: i32,
    pub id_offset: i32,
    pub valid_rows: i32,
}

impl Sm8HeadTopk {
    /// Writes `[num_tokens, top_k]` FP32 scores and INT32 ids, best first.
    pub fn run(
        &self,
        input: DevicePtr,
        num_tokens: i32,
        out_vals: DeviceMutPtr,
        out_ids: DeviceMutPtr,
        workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let (weight, scales) = self.head.plane_ptrs();
        let desc = OnecatLmHeadSm8TopkDesc {
            input: input.as_ptr(),
            scan_weight: self.scan_weight.as_ptr(),
            scan_scales: self.scan_scales.as_ptr(),
            weight,
            scales,
            out_vals: out_vals.as_typed_mut_ptr::<f32>(),
            out_ids: out_ids.as_typed_mut_ptr::<i32>(),
            workspace: workspace.as_mut_ptr(),
            workspace_bytes: workspace.len(),
            m: num_tokens,
            n: self.head.n_pad,
            k: self.head.k,
            top_k: self.top_k,
            id_offset: self.id_offset,
            valid_rows: self.valid_rows,
        };
        check(unsafe { ffi::onecat_lm_head_sm8_topk(&desc, stream) })?;
        Ok(())
    }
}

/// Some output rows in the 4-bit scan layout: the whole scan copy or a short list of its rows.
#[derive(Debug, Clone, Copy)]
pub struct Sm8ScanRows {
    pub weight: DevicePtr,
    pub scales: DevicePtr,
    pub n: i32,
    pub k: i32,
}

impl Sm8ScanRows {
    /// Copies `count` rows into `dst`; `pairs` is `[count, 2]` INT32: source row, destination row.
    pub fn copy_rows_to(
        &self,
        dst: &Self,
        pairs: DevicePtr,
        count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.k != dst.k {
            bail!("SM8 scan rows: width {} into width {}", self.k, dst.k);
        }
        let desc = OnecatLmHeadScanCopyDesc {
            src_weight: self.weight.as_ptr(),
            src_scales: self.scales.as_ptr(),
            dst_weight: dst.weight.as_ptr().cast_mut(),
            dst_scales: dst.scales.as_ptr().cast_mut(),
            rows: pairs.as_typed_ptr::<i32>(),
            src_n: self.n,
            dst_n: dst.n,
            k: self.k,
            count,
        };
        check(unsafe { ffi::onecat_lm_head_scan_copy_rows(&desc, stream) })?;
        Ok(())
    }
}

/// Best `top_k` rows per token by their 4-bit scores alone. `row_ids[row]` is the word of a row,
/// -1 for an empty one; empty rows never win.
#[derive(Debug, Clone, Copy)]
pub struct Sm8ScanTopk {
    pub rows: Sm8ScanRows,
    pub row_ids: DevicePtr,
    pub top_k: i32,
}

impl Sm8ScanTopk {
    /// Writes `[num_tokens, top_k]` FP32 scores and INT32 words, best first.
    pub fn run(
        &self,
        input: DevicePtr,
        num_tokens: i32,
        out_vals: DeviceMutPtr,
        out_ids: DeviceMutPtr,
        workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let desc = OnecatLmHeadScanTopkDesc {
            input: input.as_ptr(),
            scan_weight: self.rows.weight.as_ptr(),
            scan_scales: self.rows.scales.as_ptr(),
            row_ids: self.row_ids.as_typed_ptr::<i32>(),
            out_vals: out_vals.as_typed_mut_ptr::<f32>(),
            out_ids: out_ids.as_typed_mut_ptr::<i32>(),
            workspace: workspace.as_mut_ptr(),
            workspace_bytes: workspace.len(),
            m: num_tokens,
            n: self.rows.n,
            k: self.rows.k,
            top_k: self.top_k,
        };
        check(unsafe { ffi::onecat_lm_head_scan_topk(&desc, stream) })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(n_pad: i32, k: i32, planes: u8) -> Sm8Matrix {
        let at = |plane: u8| DevicePtr::from_raw_u64(if plane < planes { 64 } else { 0 });
        Sm8Matrix {
            weight: at(0),
            scales: at(0),
            weight_lo: at(1),
            scales_lo: at(1),
            n_pad,
            k,
        }
    }

    #[test]
    fn builder_groups_parts_by_segment_and_expands_planes() {
        let (x, y) = (DevicePtr::null(), DeviceMutPtr::null());
        let fp16 = OnecatDtype::ONECAT_DTYPE_FP16;
        let m = Sm8Multi::new(4, 16.0)
            .segment(y, 0, 2560, Sm8Act::None, fp16)
            .and_then(|b| b.part(x, 0, &matrix(2560, 5632, 1)))
            .and_then(|b| b.segment(y, 64, 20, Sm8Act::None, fp16))
            .and_then(|b| b.part(x, 0, &matrix(64, 5632, 2)))
            .and_then(|b| b.segment(y, 0, 5632, Sm8Act::ClampedRelu2, fp16))
            .and_then(|b| b.part(x, 0, &matrix(5632, 3584, 1)))
            .and_then(|b| b.part(x, 1536, &matrix(5632, 768, 1)))
            .unwrap();
        let d = m.desc();
        assert_eq!((d.num_segments, d.num_parts, d.m), (3, 5, 4));
        let span = |i: usize| (d.segments[i].first_part, d.segments[i].num_parts);
        assert_eq!((span(0), span(1), span(2)), ((0, 1), (1, 2), (3, 2)));
        assert_eq!((d.segments[0].act, d.segments[2].act), (0, 1));
        assert_eq!((d.parts[4].k, d.parts[4].input_stride), (768, 1536));
    }

    #[test]
    fn scan_copy_is_four_bits_plus_one_scale_per_128_inputs() {
        // The planner budgets the same total (`estimate_mistral5_lm_scan_bytes`).
        let bytes = matrix(131_072, 5632, 2).scan_bytes();
        assert_eq!(bytes, Some((369_098_752, 11_534_336)));
        for (n, k) in [
            (1984, 5632),
            (131_072, 100),
            (131_100, 5632),
            (1 << 19, 128),
        ] {
            assert_eq!(matrix(n, k, 1).scan_bytes(), None, "n={n} k={k}");
        }
    }

    #[test]
    fn builder_rejects_bad_shapes() {
        let (x, y) = (DevicePtr::null(), DeviceMutPtr::null());
        let fp32 = OnecatDtype::ONECAT_DTYPE_FP32;
        assert!(
            Sm8Multi::new(1, 0.0)
                .part(x, 0, &matrix(64, 128, 1))
                .is_err()
        );
        let seg = Sm8Multi::new(1, 0.0)
            .segment(y, 0, 65, Sm8Act::None, fp32)
            .unwrap();
        assert!(seg.part(x, 0, &matrix(64, 128, 1)).is_err());
        assert!(seg.part(x, 0, &matrix(128, 128, 1)).is_ok());
        let full = seg
            .part(x, 0, &matrix(128, 128, 2))
            .and_then(|b| b.part(x, 0, &matrix(128, 128, 2)))
            .unwrap();
        assert!(full.part(x, 0, &matrix(128, 128, 1)).is_err());
        assert_eq!(matrix(64, 128, 2).planes(), 2);
        assert_eq!(matrix(64, 128, 2).first_plane().planes(), 1);
    }
}
