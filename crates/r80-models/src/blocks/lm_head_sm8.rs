// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Model-Agnostic SM80 Sign-Magnitude INT8 LM-Head Adapter.
//
// Isolated standalone module for Ampere SM80 INT8-g128 LM-head quantization,
// packing, and `m16n8k16` TensorCore forward dispatch across any model family.

use std::sync::OnceLock;

use anyhow::Result;
use r80_ops::linear as ops_linear;
use r80_ops::lm_head as ops_lm_head;
use r80_ops::sm8 as ops_sm8;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session, Sm8Act, Sm8HeadTopk,
    Sm8Matrix, Sm8Multi, Sm8ScanRows,
};
use tracing::{info, warn};

use super::is_unsupported;
use super::lm_head::UnifiedLmHead;
use super::lm_head_quant::PackedQpnWeight;
use super::lm_head_weight::LmHeadWeight;

/// Model-agnostic SM80 sign-magnitude INT8 LM-head weight (`m16n8k16` FP16/BF16 TensorCore).
pub struct Sm8LmHeadWeight {
    pub w_packed: DeviceBuffer,
    pub scales_packed: DeviceBuffer,
    pub vocab_local: i32,
    pub hidden_size: i32,
    pub group_size: i32,
    pub is_fp16: bool,
}

/// 4-bit copy of a pack-file SM8 head. A scan over it picks 32 rows per GPU and token, which are
/// then scored from the SM8 planes: the same best row as a full pass, for a quarter of the bytes.
pub struct Sm8ScanCopy {
    weight: DeviceBuffer,
    scales: DeviceBuffer,
}

/// Bytes of the 4-bit scan copy for a pack-file SM8 head, 0 for every other head.
pub fn sm8_scan_bytes(weight: &LmHeadWeight) -> usize {
    match weight {
        LmHeadWeight::Linear(w) => w
            .as_sm8()
            .and_then(Sm8Matrix::scan_bytes)
            .map_or(0, |(codes, scales)| codes + scales),
        _ => 0,
    }
}

/// Returns `false` only when the user explicitly disabled SM8 INT8 LM-head via `ONECAT_SM8_LM_HEAD=0`.
#[inline]
fn sm8_lm_head_env_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("ONECAT_SM8_LM_HEAD") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    })
}

/// Packs a row-major `[vocab_local, hidden_size]` sign-magnitude INT8 weight + BF16 group scales
/// into SM80 `m16n8k16` interleaved layout (`onecat_gemm_sm8_pack_weights`).
#[allow(dead_code)]
pub fn pack_sm8_lm_head(
    sess: &Session,
    w_sm8_row_major: DevicePtr,
    scales_bf16: DevicePtr,
    vocab_local: i32,
    hidden_size: i32,
    group_size: i32,
    stream: OnecatStream,
) -> Result<Option<Sm8LmHeadWeight>> {
    if w_sm8_row_major.is_null()
        || scales_bf16.is_null()
        || vocab_local <= 0
        || hidden_size <= 0
        || group_size <= 0
        || (vocab_local % 64) != 0
        || (hidden_size % 128) != 0
        || (hidden_size % group_size) != 0
    {
        return Ok(None);
    }
    let num_groups = hidden_size / group_size;
    let w_bytes = (vocab_local as usize) * (hidden_size as usize);
    let s_bytes = (vocab_local as usize) * (num_groups as usize) * 2;
    let w_packed = sess.alloc_buffer(w_bytes)?;
    let scales_packed = sess.alloc_buffer(s_bytes)?;
    ops_lm_head::gemm_sm8_pack_weights(
        &ops_lm_head::Sm8PackWeightsArgs {
            q_sm8: w_sm8_row_major,
            scales_bf16,
            out_weight_packed: DeviceMutPtr::from_buf(&w_packed),
            out_scales_packed: DeviceMutPtr::from_buf(&scales_packed),
            n: vocab_local,
            k: hidden_size,
            num_groups,
        },
        stream,
    )?;
    Ok(Some(Sm8LmHeadWeight {
        w_packed,
        scales_packed,
        vocab_local,
        hidden_size,
        group_size,
        is_fp16: false,
    }))
}

/// Quantizes & packs a vocab-owned row-major `[vocab_local, hidden_size]` FP16 LM head into
/// SM80 sign-magnitude INT8-g128 (`m16n8k16` FP16 TensorCore), halving HBM traffic on Ampere
/// while gracefully returning `Ok(None)` on SM70, tight VRAM, or `ONECAT_SM8_LM_HEAD=0`.
#[allow(clippy::too_many_arguments)]
pub fn quant_pack_sm8_lm_head_fp16(
    sess: &Session,
    lm_head_fp16: DevicePtr,
    vocab_owned: bool,
    vocab_local: i32,
    hidden_size: i32,
    group_size: i32,
    rank: usize,
    stream: OnecatStream,
) -> Result<Option<Sm8LmHeadWeight>> {
    if !sm8_lm_head_env_enabled()
        || !vocab_owned
        || lm_head_fp16.is_null()
        || (lm_head_fp16.as_u64() & 15) != 0
        || vocab_local < 64
        || (vocab_local % 64) != 0
        || hidden_size < 128
        || (hidden_size % 128) != 0
        || (group_size != 0 && group_size != 32 && group_size != 128)
    {
        return Ok(None);
    }
    let gs = if group_size == 0 {
        hidden_size
    } else {
        group_size
    };
    if (hidden_size % gs) != 0 {
        return Ok(None);
    }
    let num_groups = hidden_size / gs;
    let w_bytes = (vocab_local as usize) * (hidden_size as usize);
    let s_bytes = (vocab_local as usize) * (num_groups as usize) * 2;
    let (Ok(w_packed), Ok(scales_packed)) =
        (sess.alloc_buffer(w_bytes), sess.alloc_buffer(s_bytes))
    else {
        if rank == 0 {
            warn!(
                vocab_local,
                "insufficient VRAM headroom for SM8 INT8 LM head; keeping FP16 LM head"
            );
        }
        return Ok(None);
    };
    match ops_lm_head::gemm_sm8_quant_pack_fp16(
        lm_head_fp16,
        DeviceMutPtr::from_buf(&w_packed),
        DeviceMutPtr::from_buf(&scales_packed),
        vocab_local,
        hidden_size,
        group_size,
        stream,
    ) {
        Ok(()) => {
            if rank == 0 {
                let mb = (w_bytes + s_bytes) as f64 / (1024.0 * 1024.0);
                info!(
                    rows_per_rank = vocab_local,
                    hidden_size,
                    group_size,
                    vram_mb = format!("{mb:.1}"),
                    "initialized SM80 sign-magnitude INT8 LM head (FP16 m16n8k16 TensorCore)"
                );
            }
            Ok(Some(Sm8LmHeadWeight {
                w_packed,
                scales_packed,
                vocab_local,
                hidden_size,
                group_size,
                is_fp16: true,
            }))
        }
        Err(e) if is_unsupported(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Packs ONLY the INT4-QPN4 LM-head copy (without allocating an unused INT8-QPN8 copy when
/// SM8 INT8 is already handling target/general logits).
pub fn pack_qpn4_lm_head_local(
    sess: &Session,
    lm_head_fp16: DevicePtr,
    vocab_owned: bool,
    vocab_local: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<Option<PackedQpnWeight>> {
    if !vocab_owned
        || lm_head_fp16.is_null()
        || vocab_local <= 0
        || (vocab_local % 32) != 0
        || hidden_size <= 0
        || (hidden_size % 64) != 0
    {
        return Ok(None);
    }
    let codes_bytes = ((vocab_local as usize) * (hidden_size as usize)) / 2;
    let scales_bytes = ((hidden_size as usize) / 64) * (vocab_local as usize) * 2;
    match (
        sess.alloc_buffer(codes_bytes),
        sess.alloc_buffer(scales_bytes),
    ) {
        (Ok(codes), Ok(scales_f16)) => {
            ops_linear::int4_qpn4_quant_pack_fp16(
                lm_head_fp16,
                DeviceMutPtr::from_buf(&codes),
                DeviceMutPtr::from_buf(&scales_f16),
                vocab_local,
                hidden_size,
                stream,
            )?;
            Ok(Some(PackedQpnWeight {
                codes,
                scales_f16,
                n: vocab_local,
                k: hidden_size,
            }))
        }
        _ => {
            warn!(
                vocab_local,
                "insufficient VRAM headroom for INT4-QPN4 draft LM head; using SM8 INT8/FP16"
            );
            Ok(None)
        }
    }
}

/// Launches SM80 sign-magnitude INT8 LM-head GEMM (`FP16/BF16 -> FP16/BF16/FP32`) for any model.
pub fn forward_sm8_lm_head(
    sess: &Session,
    head: &Sm8LmHeadWeight,
    input: DevicePtr,
    out_logits: DeviceMutPtr,
    num_rows: i32,
    out_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    ops_lm_head::gemm_sm8_lm_head(
        sess,
        &ops_lm_head::Sm8LmHeadDesc {
            input: input.as_ptr(),
            weight_packed: head.w_packed.as_ptr(),
            scales_packed: head.scales_packed.as_ptr(),
            output: out_logits.as_mut_ptr(),
            input_row_stride: head.hidden_size as i64,
            output_row_stride: head.vocab_local as i64,
            m: num_rows,
            n: head.vocab_local,
            k: head.hidden_size,
            group_size: head.group_size,
            cfg: -1,
            out_fp32,
            is_fp16: head.is_fp16,
        },
        stream,
    )
}

impl UnifiedLmHead {
    /// Initializes SM80 sign-magnitude INT8-g128 LM head (FP16 TensorCore `m16n8k16`),
    /// returning `true` when active (gracefully returns `false` on SM70 or `ONECAT_SM8_LM_HEAD=0`).
    pub fn init_sm8_int8_head(&mut self, sess: &Session, stream: OnecatStream) -> Result<bool> {
        if let Some(fp16_ptr) = self.weight.as_fp16_ptr() {
            self.sm8_int8 = quant_pack_sm8_lm_head_fp16(
                sess,
                fp16_ptr,
                self.vocab_owned(),
                self.vocab_local,
                self.hidden_size,
                128,
                self.rank,
                stream,
            )?;
        }
        Ok(self.sm8_int8.is_some())
    }

    /// Initializes ONLY the INT4-QPN4 draft/certify LM head copy without allocating `qpn8_target`.
    pub fn init_qpn4_draft_head(&mut self, sess: &Session, stream: OnecatStream) -> Result<()> {
        if let Some(fp16_ptr) = self.weight.as_fp16_ptr() {
            self.qpn4_draft = pack_qpn4_lm_head_local(
                sess,
                fp16_ptr,
                self.vocab_owned(),
                self.vocab_local,
                self.hidden_size,
                stream,
            )?;
        }
        Ok(())
    }

    /// Gives the FP16 rows up when the 8-bit and the 4-bit copy can do everything without them. Afterwards a verify step
    /// scores every word with the 8-bit copy and takes the best one from there. `false`: the rows are still needed.
    pub fn give_up_fp16(&mut self) -> bool {
        let raw = matches!(self.weight, LmHeadWeight::RawFp16(p) if !p.is_null());
        let copies = self.sm8_int8.as_ref().is_some_and(|w| w.is_fp16) && self.qpn4_draft.is_some();
        if raw && copies {
            self.weight = LmHeadWeight::Only8Bit;
        }
        raw && copies
    }

    /// The pack-file SM8 matrix behind this head, when this rank owns a vocabulary slice.
    fn sm8_matrix(&self) -> Option<&Sm8Matrix> {
        match self.weight {
            LmHeadWeight::Linear(ref w) if self.vocab_owned() => w.as_sm8(),
            _ => None,
        }
    }

    /// Bytes [`Self::init_sm8_scan`] would allocate. The answer is the same on every TP rank.
    pub fn missing_sm8_scan_bytes(&self) -> usize {
        // The last rank must keep at least one real row, or it could not answer a top-k request.
        let real_rows_everywhere = self.unpadded_vocab_size <= 0
            || self.unpadded_vocab_size > self.vocab_size - self.vocab_local;
        if self.sm8_scan.is_some() || self.sm8_matrix().is_none() || !real_rows_everywhere {
            return 0;
        }
        sm8_scan_bytes(&self.weight)
    }

    /// Builds the 4-bit scan copy; `Ok(false)` when this head does not use one.
    pub fn init_sm8_scan(&mut self, sess: &Session, stream: OnecatStream) -> Result<bool> {
        if self.missing_sm8_scan_bytes() == 0 {
            return Ok(false);
        }
        let Some(mat) = self.sm8_matrix().copied() else {
            return Ok(false);
        };
        let Some((codes, scale_bytes)) = mat.scan_bytes() else {
            return Ok(false);
        };
        let weight = sess.alloc_buffer(codes)?;
        let scales = sess.alloc_buffer(scale_bytes)?;
        ops_sm8::lm_head_sm8_scan_pack(
            &mat,
            DeviceMutPtr::from_buf(&weight),
            DeviceMutPtr::from_buf(&scales),
            stream,
        )?;
        if self.rank == 0 {
            info!(
                rows_per_rank = mat.n_pad,
                vram_mb = (codes + scale_bytes) >> 20,
                "built the 4-bit scan copy of the SM8 LM head"
            );
        }
        self.sm8_scan = Some(Sm8ScanCopy { weight, scales });
        Ok(true)
    }

    /// This rank's whole 4-bit scan copy, one row per word from `vocab_offset` on.
    pub fn sm8_scan_rows(&self) -> Option<Sm8ScanRows> {
        let (scan, mat) = (self.sm8_scan.as_ref()?, self.sm8_matrix()?);
        Some(Sm8ScanRows {
            weight: DevicePtr::from_buf(&scan.weight),
            scales: DevicePtr::from_buf(&scan.scales),
            n: mat.n_pad,
            k: mat.k,
        })
    }

    /// Best `top_k` (at most 32) rows of this rank per token, or `None` without a scan copy.
    pub fn sm8_topk(&self, top_k: i32) -> Option<Sm8HeadTopk> {
        let scan = self.sm8_scan.as_ref()?;
        let valid_rows = if self.unpadded_vocab_size > 0 {
            (self.unpadded_vocab_size - self.vocab_offset).min(self.vocab_local)
        } else {
            self.vocab_local
        };
        Some(Sm8HeadTopk {
            head: *self.sm8_matrix()?,
            scan_weight: DevicePtr::from_buf(&scan.weight),
            scan_scales: DevicePtr::from_buf(&scan.scales),
            top_k,
            id_offset: self.vocab_offset,
            valid_rows,
        })
    }

    /// Whether a verify step finds its best words without filling `d_logits`.
    pub fn finds_words_without_scores(&self) -> bool {
        self.has_qpn4_certify() || self.sm8_topk(1).is_some()
    }

    /// Projects into `d_logits` with the first SM8 plane only: half the bytes of a full pass, and
    /// 8-bit weights. Returns `Ok(false)` when the head is not a pack-file SM8 matrix.
    pub fn try_project_sm8_first_plane(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(mat) = self.sm8_matrix() else {
            return Ok(false);
        };
        Sm8Multi::new(num_rows, 0.0)
            .segment(
                DeviceMutPtr::from_buf(&self.d_logits),
                0,
                self.vocab_local,
                Sm8Act::None,
                OnecatDtype::ONECAT_DTYPE_FP16,
            )?
            .part(lm_input, 0, &mat.first_plane())?
            .run(sess, stream)?;
        Ok(true)
    }

    /// Fills `d_local_max_{vals,ids}` from a pack-file SM8 head, leaving `d_logits` undefined.
    /// Without a scan copy only `draft` steps are served, from the first plane.
    pub fn try_sm8_local_argmax(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        draft: bool,
        workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<bool> {
        let vals = DeviceMutPtr::from_buf(&self.d_local_max_vals);
        let ids = DeviceMutPtr::from_buf(&self.d_local_max_ids);
        if let Some(op) = self.sm8_topk(1) {
            op.run(lm_input, num_rows, vals, ids, workspace, stream)?;
        } else if draft && self.try_project_sm8_first_plane(sess, lm_input, num_rows, stream)? {
            self.mask_padded_tail_fp16(num_rows, stream)?;
            ops_lm_head::local_argmax_fp16(
                DevicePtr::from_buf(&self.d_logits),
                vals,
                ids,
                num_rows,
                self.vocab_local,
                self.vocab_offset,
                stream,
            )?;
        } else {
            return Ok(false);
        }
        self.mark_local_argmax_ready();
        Ok(true)
    }

    /// Projects `[num_rows, hidden_size]` FP16 hidden states into `self.d_logits` via SM80 INT8
    /// when initialized and 16-byte aligned; returns `Ok(true)` if dispatched.
    #[inline]
    pub(super) fn try_project_sm8_logits(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if let Some(ref sm8) = self.sm8_int8
            && sm8.is_fp16
            && (lm_input.as_u64() & 15) == 0
        {
            forward_sm8_lm_head(
                sess,
                sm8,
                lm_input,
                DeviceMutPtr::from_buf(&self.d_logits),
                num_rows,
                false,
                stream,
            )?;
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use r80_ops::mem as ops_mem;
    use r80_plan::{LmHeadAccelPolicy, LmHeadTop1Policy};

    use super::super::lm_head::LmHeadConfig;
    use super::*;
    use crate::LinearWeight;

    const ROWS: usize = 12;

    fn random_u32s(seed: &mut u32, len: usize) -> Vec<u32> {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            *seed
        };
        (0..len).map(|_| next()).collect()
    }

    fn greedy(lm: &UnifiedLmHead, stream: OnecatStream) -> Result<Vec<i32>> {
        let out = DeviceMutPtr::from_buf(&lm.d_verify_tokens);
        lm.finish_greedy_argmax(None, ROWS as i32, out, false, false, false, stream)?;
        let mut tokens = vec![0i32; ROWS];
        lm.d_verify_tokens.copy_to_host_slice(&mut tokens, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(tokens)
    }

    #[test]
    #[ignore = "requires one free SM80 GPU"]
    fn scan_copy_picks_the_same_rows_as_a_full_pass_gpu() -> Result<()> {
        let sess = Session::new(0)?;
        let stream = sess.compute_stream();
        let (n, k, real) = (4096usize, 1408usize, 2000usize);
        let mut seed = 7u32;
        // Every byte pattern is a valid SM8 plane. The second one is 256 times smaller.
        let mut planes = Vec::new();
        for unit in [0x1400u16, 0x0040] {
            let weight = sess.alloc_buffer(n * k)?;
            weight.copy_from_host_slice(&random_u32s(&mut seed, n * k / 4), stream)?;
            let scales = sess.alloc_buffer(n * k / 64)?;
            scales.copy_from_host_slice(&vec![unit; n * k / 128], stream)?;
            planes.push((weight, scales));
        }
        let ptr = DevicePtr::from_buf;
        let head = Sm8Matrix {
            weight: ptr(&planes[0].0),
            scales: ptr(&planes[0].1),
            weight_lo: ptr(&planes[1].0),
            scales_lo: ptr(&planes[1].1),
            n_pad: n as i32,
            k: k as i32,
        };
        // FP16 hidden states of either sign with exponents around 1.
        let hidden: Vec<u32> = random_u32s(&mut seed, ROWS * k / 2)
            .iter()
            .map(|r| (r & 0x87FF_87FF) | 0x3800_3800)
            .collect();
        let d_hidden = sess.alloc_buffer(ROWS * k * 2)?;
        d_hidden.copy_from_host_slice(&hidden, stream)?;
        let ws = sess.alloc_buffer(8 << 20)?;

        let cfg = LmHeadConfig {
            rank: 0,
            tp_size: 1,
            vocab_size: n as i32,
            hidden_size: k as i32,
            vocab_local: n as i32,
            vocab_offset: 0,
            sharded: false,
            max_logit_rows: ROWS,
            max_full_logit_rows: 1,
            max_last_hidden_rows: 1,
            alloc_packed_argmax: false,
            alloc_verify_tokens: ROWS,
            lm_head_policy: LmHeadAccelPolicy::FullVocabQpn,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
            weight: LmHeadWeight::Linear(LinearWeight::Sm8(head)),
        };
        // Rows from `real` on are padding; about half of the tokens would pick one of them.
        let mut lm = UnifiedLmHead::new(&sess, cfg, stream)?.with_unpadded_vocab_size(real as i32);
        let (x, m) = (ptr(&d_hidden), ROWS as i32);
        lm.project_and_local_argmax(
            &sess,
            x,
            m,
            DeviceMutPtr::from_buf(&ws),
            ws.len(),
            8,
            0,
            stream,
        )?;
        let full = greedy(&lm, stream)?;
        assert!(full.iter().all(|&t| (t as usize) < real), "{full:?}");

        // Without the copy only draft steps are served, from the first plane.
        assert!(!lm.try_sm8_local_argmax(&sess, x, m, false, &ws, stream)?);
        assert!(lm.try_sm8_local_argmax(&sess, x, m, true, &ws, stream)?);
        assert_eq!(lm.missing_sm8_scan_bytes(), n * k / 2 + n * k / 64);
        assert!(lm.init_sm8_scan(&sess, stream)?);
        assert_eq!(lm.missing_sm8_scan_bytes(), 0);
        assert!(lm.try_sm8_local_argmax(&sess, x, m, false, &ws, stream)?);
        assert_eq!(greedy(&lm, stream)?, full);

        let (d_vals, d_ids) = (
            sess.alloc_buffer(ROWS * 32 * 4)?,
            sess.alloc_buffer(ROWS * 32 * 4)?,
        );
        let top = lm.sm8_topk(32).expect("scan copy is ready");
        let (out_vals, out_ids) = (
            DeviceMutPtr::from_buf(&d_vals),
            DeviceMutPtr::from_buf(&d_ids),
        );
        top.run(x, m, out_vals, out_ids, &ws, stream)?;
        let (mut vals, mut ids) = (vec![0f32; ROWS * 32], vec![0i32; ROWS * 32]);
        d_vals.copy_to_host_slice(&mut vals, stream)?;
        d_ids.copy_to_host_slice(&mut ids, stream)?;
        ops_mem::stream_sync(stream)?;
        for (row, &best) in full.iter().enumerate() {
            let (v, i) = (&vals[row * 32..][..32], &ids[row * 32..][..32]);
            assert_eq!(i[0], best);
            assert!(v.is_sorted_by(|a, b| a >= b), "{v:?}");
            assert!(i.iter().all(|&t| (0..real as i32).contains(&t)), "{i:?}");
        }
        Ok(())
    }
}
