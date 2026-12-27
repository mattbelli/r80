// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Lossless Leviathan Stochastic Draft Sampling (Top-32)
// for Mistral 5 (NemoChonk) Built-in MTP3, decided on the host. `mtp_sample.rs` does the same on
// the card; this path serves what the card cannot (penalties, masks, logprobs, FP16 heads).
//
// Theorem 1 (Leviathan et al. 2023): drawing `d_s ~ q_s` from ANY discrete proposal `q_s`
// (here exact normalized Top-32 QPN8 or SM8 draft logits filtered with the request's T/min_p/top_k/top_p)
// and verifying with `accept w.p. min(1, p(d)/q(d))`, residual `norm(max(0, p - q))` preserves
// the EXACT target output distribution `p` with 0.000000 shift while lifting sampling acceptance.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::ptr;

use anyhow::{Result, ensure};
use r80_ops::comm as ops_comm;
use r80_ops::lm_head as ops_lm_head;
use r80_ops::mem as ops_mem;
use r80_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatLmHeadQpnDesc, OnecatStream,
    PinnedBuf, Session,
};

use crate::{DraftSamplingSpec, DraftTopKDist};

use super::types::Mistral5Rank;

pub(super) const STOCHASTIC_DRAFT_TOPK: usize = 32;
pub(super) const STOCHASTIC_DRAFT_MAX_BATCH: usize = 64;
const DRAFT_SEED_DOMAIN: u64 = 0xD4AF_75EE_D000_0001;
const DRAFT_STEP_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Lazily allocated scratch for Top-32 stochastic drafting (`<= 80 KiB` total).
pub(super) struct MtpStochasticScratch {
    d_local_u32: DeviceBuffer,
    d_gather_u32: Option<DeviceBuffer>,
    h_gather_u32: PinnedBuf<u32>,
    h_next_tok: PinnedBuf<i32>,
    world_size: usize,
}

impl MtpStochasticScratch {
    fn alloc(sess: &Session, world_size: usize) -> Result<Self> {
        let ws = world_size.max(1);
        let local_u32s = STOCHASTIC_DRAFT_MAX_BATCH * STOCHASTIC_DRAFT_TOPK * 2;
        let gather_u32s = ws * local_u32s;
        Ok(Self {
            d_local_u32: sess.alloc_buffer(local_u32s * 4)?,
            d_gather_u32: if ws > 1 {
                Some(sess.alloc_buffer(gather_u32s * 4)?)
            } else {
                None
            },
            h_gather_u32: PinnedBuf::zeroed(gather_u32s)?,
            h_next_tok: PinnedBuf::filled(STOCHASTIC_DRAFT_MAX_BATCH, 0i32)?,
            world_size: ws,
        })
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn uniform_f32(seed: u64) -> f32 {
    let bits = (splitmix64(seed) >> 40) as u32;
    (bits as f32) * (1.0f32 / 16_777_216.0f32)
}

#[inline]
fn better_cand(va: f32, ia: i32, vb: f32, ib: i32) -> bool {
    (va > vb) || (va == vb && ia < ib)
}

/// Merges `tp_size` sorted Top-32 shard slices for one row into a sorted global Top-32,
/// applies the request's `(temperature, min_p, top_k, top_p)` filtering, normalizes to
/// exact sum `1.0`, and draws one draft token `d ~ q`.
#[allow(clippy::too_many_arguments)]
pub(super) fn merge_filter_sample_draft_row(
    gathered: &[u32],
    tp_size: usize,
    num_rows: usize,
    row: usize,
    spec: DraftSamplingSpec,
    step: usize,
    out_ids: &mut [i32],
    out_probs: &mut [f32],
) -> i32 {
    let k = STOCHASTIC_DRAFT_TOPK;
    let rank_stride = num_rows * 2 * k;
    let mut cands: [(f32, i32); STOCHASTIC_DRAFT_TOPK] = [(f32::NEG_INFINITY, i32::MAX); 32];
    let mut cursors = [0usize; 16];
    let n_shards = tp_size.clamp(1, cursors.len());

    let mut n_valid = 0usize;
    for slot in cands.iter_mut().take(k) {
        let mut best_r: Option<(usize, f32, i32)> = None;
        for (r, cur) in cursors.iter().enumerate().take(n_shards) {
            if *cur >= k {
                continue;
            }
            let base = r * rank_stride;
            let v = f32::from_bits(gathered[base + row * k + *cur]);
            let id = gathered[base + num_rows * k + row * k + *cur] as i32;
            if id < 0 || !v.is_finite() {
                continue;
            }
            if best_r.is_none_or(|(_, bv, bi)| better_cand(v, id, bv, bi)) {
                best_r = Some((r, v, id));
            }
        }
        let Some((r, v, id)) = best_r else {
            break;
        };
        *slot = (v, id);
        cursors[r] += 1;
        n_valid += 1;
    }

    out_ids.fill(-1);
    out_probs.fill(0.0);
    if n_valid == 0 {
        out_ids[0] = 0;
        out_probs[0] = 1.0;
        return 0;
    }

    let raw_inv_t = if spec.temperature > 0.0 {
        spec.temperature.recip()
    } else {
        1.0
    };
    let greedy = spec.temperature.is_nan()
        || spec.temperature <= 0.0
        || !raw_inv_t.is_finite()
        || spec.top_k == 1;
    if greedy {
        out_ids[0] = cands[0].1;
        out_probs[0] = 1.0;
        return cands[0].1;
    }

    let eff_k = if spec.top_k > 0 && (spec.top_k as usize) < n_valid {
        spec.top_k as usize
    } else {
        n_valid
    };
    let max_v = cands[0].0;
    let mut weights = [0.0f32; STOCHASTIC_DRAFT_TOPK];
    let mut sum_w = 0.0f32;
    for i in 0..eff_k {
        let mut w = ((cands[i].0 - max_v) * raw_inv_t).exp();
        if spec.min_p > 0.0 && i > 0 && w < spec.min_p {
            w = 0.0;
        }
        weights[i] = w;
        sum_w += w;
    }

    if spec.top_p > 0.0 && spec.top_p < 1.0 && sum_w > 0.0 {
        let inv_sum = sum_w.recip();
        let mut cum = 0.0f32;
        for i in 0..eff_k {
            if weights[i] <= 0.0 {
                continue;
            }
            let keep = i == 0
                || cum < spec.top_p
                || (cands[i].0 == cands[i - 1].0 && weights[i - 1] > 0.0);
            cum += weights[i] * inv_sum;
            if !keep {
                weights[i] = 0.0;
            }
        }
    }

    let mut filt_sum = 0.0f64;
    let mut kept = 0usize;
    for i in 0..eff_k {
        if weights[i] > 0.0 {
            out_ids[kept] = cands[i].1;
            out_probs[kept] = weights[i];
            filt_sum += weights[i] as f64;
            kept += 1;
        }
    }
    if filt_sum <= 0.0 || kept == 0 {
        out_ids[0] = cands[0].1;
        out_probs[0] = 1.0;
        return cands[0].1;
    }

    let inv_filt = 1.0 / filt_sum;
    for p in out_probs.iter_mut().take(kept) {
        *p = ((*p as f64) * inv_filt) as f32;
    }

    let draw_seed =
        (spec.seed ^ DRAFT_SEED_DOMAIN).wrapping_add((step as u64).wrapping_mul(DRAFT_STEP_MIX));
    let u = uniform_f32(draw_seed);
    let mut acc = 0.0f32;
    let mut chosen = out_ids[kept - 1];
    for i in 0..kept {
        acc += out_probs[i];
        if u < acc {
            chosen = out_ids[i];
            break;
        }
    }
    chosen
}

impl Mistral5Rank {
    /// Checks whether this rank's head can return the Top-32 rows that stochastic drafting needs:
    /// an SM8 head with its 4-bit scan copy, or an INT8-QPN8 head.
    #[inline]
    pub(super) fn can_run_stochastic_draft(&self, actual_b: usize) -> bool {
        let head_ready = self
            .lm_head
            .sm8_topk(STOCHASTIC_DRAFT_TOPK as i32)
            .is_some()
            || self.lm_head.qpn8_target().is_some_and(|pw8| {
                let (n, k) = (pw8.n as usize, self.shared.ctx.hidden_size as usize);
                n >= STOCHASTIC_DRAFT_TOPK
                    && n.is_multiple_of(32)
                    && k >= 128
                    && k.is_multiple_of(128)
            });
        head_ready
            && actual_b > 0
            && actual_b <= STOCHASTIC_DRAFT_MAX_BATCH
            && self.shared.ctx.tp_size <= 16
    }

    /// Writes `[actual_b, 32]` scores and then ids of this rank's best rows into `d_local_u32`.
    fn local_draft_top32(
        &self,
        lm_input: DevicePtr,
        actual_b: usize,
        d_local_u32: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let out_vals = DeviceMutPtr::from_buf(d_local_u32);
        let out_ids =
            DeviceMutPtr::from_buf_offset(d_local_u32, actual_b * STOCHASTIC_DRAFT_TOPK * 4);
        let (rows, top, ws) = (
            actual_b as i32,
            STOCHASTIC_DRAFT_TOPK as i32,
            &self.scratch.d_workspace,
        );
        if let Some(list) = self.shared.weights.draft_list.topk(top) {
            return list.run(lm_input, rows, out_vals, out_ids, ws, stream);
        }
        if let Some(head) = self.lm_head.sm8_topk(top) {
            return head.run(lm_input, rows, out_vals, out_ids, ws, stream);
        }
        let pw8 = self
            .lm_head
            .qpn8_target()
            .ok_or_else(|| anyhow::anyhow!("no Top-32 LM head for stochastic drafting"))?;
        let desc = OnecatLmHeadQpnDesc {
            input: lm_input.as_ptr(),
            codes: pw8.codes.as_ptr(),
            scales_f16: pw8.scales_f16.as_ptr(),
            fp16_weight: ptr::null(),
            out_vals: out_vals.as_typed_mut_ptr::<f32>(),
            out_ids: out_ids.as_typed_mut_ptr::<i32>(),
            m: actual_b as i32,
            n: pw8.n,
            k: self.shared.ctx.hidden_size,
            vocab_offset: self.shared.weights.vocab_offset,
            ..Default::default()
        };
        ops_lm_head::lm_head_int8_qpn8_topk_sm70(&desc, STOCHASTIC_DRAFT_TOPK as i32, stream)
    }

    /// Ranks `lm_input [specs.len(), hidden]` through the Top-32 head, merges across TP ranks,
    /// filters by `specs`, samples `d_step ~ q_step`, writes `(d_step, q_step)` into `dist`,
    /// and uploads `d_step` into `out_tok_dev` (`[specs.len()]` i32).
    #[allow(clippy::too_many_arguments)]
    fn sample_draft_step(
        &self,
        comm: Option<&Comm>,
        lm_input: DevicePtr,
        specs: &[DraftSamplingSpec],
        k_steps: usize,
        step: usize,
        out_tok_dev: DeviceMutPtr,
        st: &mut MtpStochasticScratch,
        dist: &mut DraftTopKDist,
        stream: OnecatStream,
    ) -> Result<()> {
        let (rows, tp, k_top) = (specs.len(), st.world_size, STOCHASTIC_DRAFT_TOPK);
        if self.lm_head.is_sharded() || self.shared.ctx.rank == 0 {
            self.local_draft_top32(lm_input, rows, &st.d_local_u32, stream)?;
        }
        let local_u32s = rows * k_top * 2;
        let gather_buf = if tp > 1 {
            let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
            let dst = st
                .d_gather_u32
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing d_gather_u32"))?;
            ops_comm::all_gather(
                c,
                DevicePtr::from_buf(&st.d_local_u32),
                DeviceMutPtr::from_buf(dst),
                local_u32s,
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
            dst
        } else {
            &st.d_local_u32
        };
        let gathered = &mut st.h_gather_u32[..tp * local_u32s];
        gather_buf.copy_to_host_slice(gathered, stream)?;
        ops_mem::stream_sync(stream)?;

        for (b, &spec) in specs.iter().enumerate() {
            let row_slot = b * k_steps + step;
            let off = row_slot * k_top;
            let tok = merge_filter_sample_draft_row(
                gathered,
                tp,
                rows,
                b,
                spec,
                step,
                &mut dist.ids[off..off + k_top],
                &mut dist.probs[off..off + k_top],
            );
            dist.draft_tokens[row_slot] = tok;
            st.h_next_tok[b] = tok;
        }
        ops_mem::memcpy_h2d_slice_async(out_tok_dev, &st.h_next_tok[..rows], stream)
    }

    /// Drafts `k` words per sequence with words drawn on the host from exact Top-32
    /// distributions `q_s`, for rounds the card cannot decide alone. Fills `step_io.d_token_ids`
    /// for the target verify pass and stores `DraftTopKDist` for exact Leviathan rejection in
    /// `r80-engine`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_draft_steps_stochastic(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        actual_b: usize,
        eff_b: usize,
        k: usize,
        base_max_kv_len: i32,
        max_blocks_per_seq: i32,
        specs: &[DraftSamplingSpec],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        ensure!(
            specs.len() >= actual_b,
            "draft_sampling len {} < actual_b {actual_b}",
            specs.len()
        );
        let total_drafts = actual_b * k;
        let mut dist = DraftTopKDist {
            draft_tokens: vec![0i32; total_drafts],
            ids: vec![-1i32; total_drafts * STOCHASTIC_DRAFT_TOPK],
            probs: vec![0.0f32; total_drafts * STOCHASTIC_DRAFT_TOPK],
            top_k: STOCHASTIC_DRAFT_TOPK,
        };
        let active_tp = if self.lm_head.is_sharded() {
            self.shared.ctx.tp_size.max(1)
        } else {
            1
        };
        let mut st = match self.mtp_mut()?.stochastic.take() {
            Some(st) if st.world_size == active_tp => st,
            _ => MtpStochasticScratch::alloc(sess, active_tp)?,
        };
        let this = &*self;
        let drafted = this.run_mtp_draft_steps(
            sess,
            comm,
            eff_b,
            k,
            base_max_kv_len,
            max_blocks_per_seq,
            false,
            &mut |hidden, step, out| {
                let specs = &specs[..actual_b];
                let (st, dist) = (&mut st, &mut dist);
                this.sample_draft_step(comm, hidden, specs, k, step, out, st, dist, stream)
            },
            stream,
        );
        let mtp = self.mtp_mut()?;
        mtp.stochastic = Some(st);
        drafted?;
        let drafts = dist.draft_tokens.clone();
        mtp.last_draft_dist = Some(dist);
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_filter_sample_draft_row_merges_tp4_and_normalizes_exact() {
        let k = STOCHASTIC_DRAFT_TOPK;
        let tp = 4;
        let num_rows = 1;
        let mut gathered = vec![f32::NEG_INFINITY.to_bits(); tp * 2 * k];
        for r in 0..tp {
            let base = r * 2 * k;
            for i in 0..k {
                gathered[base + k + i] = (-1i32) as u32;
            }
        }
        // Shard 0: (10.0, id=5), (8.0, id=7); Shard 2: (9.5, id=200), (2.0, id=201)
        gathered[0] = 10.0f32.to_bits();
        gathered[k] = 5u32;
        gathered[1] = 8.0f32.to_bits();
        gathered[k + 1] = 7u32;
        let b2 = 2 * 2 * k;
        gathered[b2] = 9.5f32.to_bits();
        gathered[b2 + k] = 200u32;
        gathered[b2 + 1] = 2.0f32.to_bits();
        gathered[b2 + k + 1] = 201u32;

        let spec = DraftSamplingSpec {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.005, // exp(2.0 - 10.0) = 0.000335 < 0.005 -> filtered out!
            seed: 42,
            ..DraftSamplingSpec::default()
        };
        let mut ids = [-1i32; STOCHASTIC_DRAFT_TOPK];
        let mut probs = [0.0f32; STOCHASTIC_DRAFT_TOPK];
        let tok = merge_filter_sample_draft_row(
            &gathered, tp, num_rows, 0, spec, 0, &mut ids, &mut probs,
        );
        assert_eq!(&ids[..3], &[5, 200, 7]);
        assert_eq!(ids[3], -1);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum={sum}");
        assert!(ids[..3].contains(&tok));
    }
}
