// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Mistral 5 draft and verify words picked on the card.
//
// Every rank ranks its own best 32 words, all ranks exchange these lists and run the same small
// kernel on them. So all ranks go on with the same words and a round never waits for the host.
// Rules, seeds and order are those of the host path (`mtp_stochastic.rs`, `leviathan.rs`). The
// host path still serves penalties, grammar masks, logprobs, and rows whose list may miss a word.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use anyhow::{Result, anyhow, ensure};
use r80_ops::comm as ops_comm;
use r80_ops::mem as ops_mem;
use r80_ops::spec as ops_spec;
use r80_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, ONECAT_SPEC_SAMPLE_LIST, OnecatDtype,
    OnecatSpecSampleDraftDesc, OnecatSpecSampleParams, OnecatSpecSampleVerifyDesc, OnecatStream,
    Session,
};

use crate::{DraftSamplingSpec, DraftTopKDist};

use super::mtp_sync::round_meta_offsets;
use super::types::{Mistral5MtpState, Mistral5Rank};

const LIST: usize = ONECAT_SPEC_SAMPLE_LIST;
const MAX_RANKS: usize = 8;
/// An unlisted word may beat the last listed one by this much, because lists are cut by 4-bit
/// scores (error about 0.16 per word). Measured on 1,191 rows: 0.4% go to the host, none wrongly
/// stays.
const LIST_MARGIN: f32 = 1.0;
/// INT32 words of one `OnecatSpecSampleParams` in the round metadata.
pub(super) const SAMPLING_WORDS: usize = 8;

/// Buffers of the rounds that are decided on the card.
pub(super) struct CardSampler {
    /// `[2][rows][32]` of this rank: FP32 scores, then INT32 words.
    d_local: DeviceBuffer,
    /// `[tp][2][rows][32]` of all ranks, `None` on one GPU.
    d_ranked: Option<DeviceBuffer>,
    /// `[max_batch][steps][32]`: the distribution every draft word was drawn from.
    d_q_ids: DeviceBuffer,
    d_q_probs: DeviceBuffer,
    tp: usize,
}

/// One sequence's sampling settings as `OnecatSpecSampleParams`. All zeros picks the best word.
pub(super) fn sampling_words(spec: &DraftSamplingSpec) -> [i32; SAMPLING_WORDS] {
    let half = |seed: u64, shift: u32| (seed >> shift) as u32 as i32;
    [
        spec.temperature.to_bits() as i32,
        spec.top_p.to_bits() as i32,
        spec.min_p.to_bits() as i32,
        spec.top_k,
        half(spec.request_seed, 0),
        half(spec.request_seed, 32),
        half(spec.seed, 0),
        half(spec.seed, 32),
    ]
}

/// True if a word that counts for the round came from a list that may be incomplete. `verify` and
/// `uncovered` are `[batch, k + 1]`; rows after the first rejected draft do not count.
fn needs_host(drafts: &[i32], verify: &[i32], uncovered: &[i32], k: usize) -> bool {
    drafts
        .chunks_exact(k)
        .zip(verify.chunks_exact(k + 1))
        .zip(uncovered.chunks_exact(k + 1))
        .any(|((draft, word), flag)| {
            let kept = draft.iter().zip(word).take_while(|(d, w)| d == w).count();
            flag[..=kept].iter().any(|&f| f != 0)
        })
}

impl Mistral5MtpState {
    /// Words of `d_round_out`: drafts, verify words, and one flag per verify word.
    pub(super) fn uncovered_offset(&self) -> usize {
        self.draft_out_cap + self.max_batch * (self.steps + 1)
    }
}

impl Mistral5Rank {
    /// Allocates [`CardSampler`] when this head can rank words (same answer on every TP rank) and
    /// builds the short word list for its draft steps.
    pub(super) fn init_card_sampler(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let sharded = self.lm_head.is_sharded();
        let tp = self.shared.ctx.tp_size.max(1);
        let ready = self.lm_head.sm8_topk(LIST as i32).is_some()
            && self.lm_head.can_capture_argmax(comm)
            && (sharded || tp == 1)
            && tp <= MAX_RANKS;
        let Some(ref mut mtp) = self.mtp else {
            return Ok(());
        };
        if !ready || mtp.card.is_some() {
            return Ok(());
        }
        let list_bytes = mtp.max_batch * (mtp.steps + 1) * LIST * 8;
        let q_bytes = mtp.max_batch * mtp.steps * LIST * 4;
        mtp.card = Some(CardSampler {
            d_local: sess.alloc_buffer(list_bytes)?,
            d_ranked: (tp > 1)
                .then(|| sess.alloc_buffer(tp * list_bytes))
                .transpose()?,
            d_q_ids: sess.alloc_buffer(q_bytes)?,
            d_q_probs: sess.alloc_buffer(q_bytes)?,
            tp,
        });
        let w = &self.shared.weights;
        match self.lm_head.sm8_scan_rows() {
            Some(full) => {
                let own = w.vocab_offset..w.vocab_offset + w.vocab_local;
                w.draft_list.build(sess, &full, own, stream)
            }
            None => Ok(()),
        }
    }

    #[inline]
    pub(super) fn has_card_sampler(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.card.is_some())
    }

    /// Where the draft graph and the verify kernel find `[eff_b]` sampling settings.
    fn sampling_params(&self, eff_b: usize, k: usize) -> Result<*const OnecatSpecSampleParams> {
        let at = round_meta_offsets(eff_b, k).sampling * 4;
        let meta = DevicePtr::from_buf_offset(&self.mtp_ref()?.d_round_meta, at);
        Ok(meta.as_typed_ptr::<OnecatSpecSampleParams>())
    }

    /// Ranks this card's words for every row of `hidden` and gathers the lists of all cards.
    /// Drafts use the short word list when there is one, verify rows always see every word.
    fn ranked_words(
        &self,
        card: &CardSampler,
        comm: Option<&Comm>,
        hidden: DevicePtr,
        rows: usize,
        draft: bool,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let vals = DeviceMutPtr::from_buf(&card.d_local);
        let ids = DeviceMutPtr::from_buf_offset(&card.d_local, rows * LIST * 4);
        let (m, top, ws) = (rows as i32, LIST as i32, &self.scratch.d_workspace);
        if let Some(list) = self.shared.weights.draft_list.topk(top).filter(|_| draft) {
            list.run(hidden, m, vals, ids, ws, stream)?;
        } else {
            let head = self.lm_head.sm8_topk(top);
            let head = head.ok_or_else(|| anyhow!("LM head lost its 4-bit scan copy"))?;
            head.run(hidden, m, vals, ids, ws, stream)?;
        }
        let local = DevicePtr::from_buf(&card.d_local);
        let Some(ref all) = card.d_ranked else {
            return Ok(local);
        };
        let comm = comm.ok_or_else(|| anyhow!("TP > 1 requires Comm"))?;
        ops_comm::all_gather(
            comm,
            local,
            DeviceMutPtr::from_buf(all),
            rows * LIST * 2,
            OnecatDtype::ONECAT_DTYPE_INT32,
            stream,
        )?;
        Ok(DevicePtr::from_buf(all))
    }

    /// Picks draft word `step` of every sequence into `out_tok` (`[eff_b]` INT32). Without a card
    /// sampler this is the best word, which suits greedy rounds and deterministic drafts.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pick_draft_words(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        hidden: DevicePtr,
        eff_b: usize,
        k: usize,
        step: usize,
        out_tok: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref card) = self.mtp_ref()?.card else {
            let rows = eff_b as i32;
            return self.run_mtp_lm_head_argmax(sess, comm, hidden, rows, out_tok, true, stream);
        };
        let ranked = self.ranked_words(card, comm, hidden, eff_b, true, stream)?;
        let desc = OnecatSpecSampleDraftDesc {
            ranked: ranked.as_ptr(),
            params: self.sampling_params(eff_b, k)?,
            out_tokens: out_tok.as_typed_mut_ptr::<i32>(),
            out_q_ids: DeviceMutPtr::from_buf(&card.d_q_ids).as_typed_mut_ptr::<i32>(),
            out_q_probs: DeviceMutPtr::from_buf(&card.d_q_probs).as_typed_mut_ptr::<f32>(),
            tp_size: card.tp as i32,
            rows: eff_b as i32,
            steps: k as i32,
            step: step as i32,
        };
        ops_spec::spec_sample_draft(&desc, stream)
    }

    /// Decides a sampled round from the verify hidden states: fills the verify words and the
    /// flags of `d_round_out`. A verify word equals its draft exactly when the draft was kept.
    pub(super) fn pick_verify_words(
        &self,
        comm: Option<&Comm>,
        hidden: DevicePtr,
        actual_b: usize,
        eff_b: usize,
        k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let card = mtp.card.as_ref();
        let card = card.ok_or_else(|| anyhow!("card sampler not initialized"))?;
        let ranked = self.ranked_words(card, comm, hidden, actual_b * (k + 1), false, stream)?;
        let out = |at: usize| {
            DeviceMutPtr::from_buf_offset(&mtp.d_round_out, at * 4).as_typed_mut_ptr::<i32>()
        };
        let desc = OnecatSpecSampleVerifyDesc {
            ranked: ranked.as_ptr(),
            params: self.sampling_params(eff_b, k)?,
            drafts: DevicePtr::from_buf(&mtp.d_round_out).as_typed_ptr::<i32>(),
            q_ids: DevicePtr::from_buf(&card.d_q_ids).as_typed_ptr::<i32>(),
            q_probs: DevicePtr::from_buf(&card.d_q_probs).as_typed_ptr::<f32>(),
            out_tokens: out(mtp.draft_out_cap),
            out_uncovered: out(mtp.uncovered_offset()),
            list_margin: LIST_MARGIN,
            tp_size: card.tp as i32,
            rows: actual_b as i32,
            steps: k as i32,
        };
        ops_spec::spec_sample_verify(&desc, stream)
    }

    /// Ends a sampled round after its words arrived in `h_round_out`. If a word may be wrong
    /// because a list was too short, the host decides the whole round again from full scores and
    /// the draft layer is synced once more. All ranks see the same flags and do the same.
    pub(super) fn finish_card_round(
        &mut self,
        sess: &Session,
        actual_b: usize,
        k: usize,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let (n_drafts, n_verify) = (actual_b * k, actual_b * (k + 1));
        let mtp = self.mtp_mut()?;
        let (words, flags) = (mtp.draft_out_cap, mtp.uncovered_offset());
        ensure!(
            flags + n_verify <= mtp.h_round_out.len(),
            "h_round_out overflow"
        );
        let drafts = mtp.h_round_out[..n_drafts].to_vec();
        let verify = mtp.h_round_out[words..words + n_verify].to_vec();
        if !needs_host(
            &drafts,
            &verify,
            &mtp.h_round_out[flags..flags + n_verify],
            k,
        ) {
            return Ok((drafts, verify));
        }
        mtp.sync_launched_in_round = false;
        mtp.sampled_on_card = false;
        let hidden = DevicePtr::from_buf(&mtp.d_verify_hidden);
        let mut dist = DraftTopKDist {
            draft_tokens: drafts.clone(),
            ids: vec![-1; n_drafts * LIST],
            probs: vec![0.0; n_drafts * LIST],
            top_k: LIST,
        };
        let card = mtp.card.as_ref();
        let card = card.ok_or_else(|| anyhow!("card sampler not initialized"))?;
        card.d_q_ids.copy_to_host_slice(&mut dist.ids, stream)?;
        card.d_q_probs.copy_to_host_slice(&mut dist.probs, stream)?;
        ops_mem::stream_sync(stream)?;
        mtp.last_draft_dist = Some(dist);
        self.project_verify_logits(sess, hidden, n_verify as i32, stream)?;
        Ok((drafts, Vec::new()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_words_up_to_the_first_rejection_need_a_complete_list() {
        // Two sequences, three drafts each. The first keeps one draft, the second keeps all.
        let drafts = [5, 6, 7, 1, 2, 3];
        let verify = [5, 9, 7, 8, 1, 2, 3, 4];
        let flags = |at: &[usize]| {
            let mut f = [0; 8];
            at.iter().for_each(|&i| f[i] = 1);
            f
        };
        for (at, want) in [
            (&[][..], false),
            (&[2, 3], false), // after the rejection of sequence 0
            (&[0], true),
            (&[1], true), // the word that replaced a draft
            (&[7], true), // the bonus word of sequence 1
        ] {
            assert_eq!(needs_host(&drafts, &verify, &flags(at), 3), want, "{at:?}");
        }
    }

    #[test]
    fn sampling_words_match_the_c_layout() {
        let spec = DraftSamplingSpec {
            temperature: 1.0,
            top_p: 0.5,
            min_p: 0.005,
            top_k: 7,
            seed: 0x1122_3344_5566_7788,
            request_seed: 0xF000_0000_0000_0002,
        };
        assert_eq!(
            size_of::<OnecatSpecSampleParams>(),
            SAMPLING_WORDS * size_of::<i32>()
        );
        let w = sampling_words(&spec);
        assert_eq!(w[0..2], [0x3F80_0000, 0x3F00_0000]);
        assert_eq!((w[2], w[3]), (0.005f32.to_bits() as i32, 7));
        assert_eq!((w[4], w[5] as u32), (2, 0xF000_0000));
        assert_eq!((w[6], w[7]), (0x5566_7788, 0x1122_3344));
        assert_eq!(sampling_words(&DraftSamplingSpec::default()), [0; 8]);
    }
}
