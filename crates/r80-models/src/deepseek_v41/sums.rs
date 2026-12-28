// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — DeepSeek-V4.1: adds up what each card has of a block's output.
//
// Three cards that only PCIe joins send each other 8-bit numbers, 16 to a scale, which costs about
// 0.7 % of a sum and saves half the bytes. `ONECAT_DSV41_SUM8=0` keeps the 16-bit rings.

use std::ptr;

use anyhow::Result;
use r80_ops::comm as ops_comm;
use r80_ops::{Comm, OnecatDtype, OnecatStream};

use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::fitq::ExpertWeights;
use super::profile::ProfileBucket;
use super::types::MoeWeights;

/// Whether 8-bit sums are wanted where the cards can do them.
pub(super) fn wanted_in_8_bits() -> bool {
    std::env::var("ONECAT_DSV41_SUM8").map_or(true, |v| v != "0")
}

impl DeepseekV41Rank {
    fn sums_in_8_bits(&self, comm: Option<&Comm>) -> bool {
        self.sum8 && comm.is_some_and(|c| ops_comm::has_q8_sums(c, self.hidden_size))
    }

    /// True when `sum_experts` adds the shared expert's output itself, so that no kernel of its own
    /// has to. In halves the other half needs the two buffers while a sum is on its way.
    pub(super) fn sum_adds_shared(&self, comm: Option<&Comm>, moe: &MoeWeights) -> bool {
        matches!(moe.experts, ExpertWeights::Fitq(_))
            && self.halves.is_whole()
            && self.sums_in_8_bits(comm)
    }

    /// Adds up the cards' shares of the attention output in `d_block_out_fp16`.
    pub(super) fn sum_attention(
        &self,
        comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.tp_size <= 1 {
            return Ok(());
        }
        let t_ar = self.layer_profiler.as_ref().and_then(|p| p.mark(stream));
        let tp_comm = require_comm(comm, "MLA output all_reduce")?;
        let share = self.block_out_fp16_rows();
        if self.sums_in_8_bits(comm) {
            let desc = ops_comm::OnecatCommSumDesc {
                part: share.as_ptr(),
                out: share.as_mut_ptr(),
                num_tokens,
                hidden_size: self.hidden_size,
                ..Default::default()
            };
            ops_comm::all_reduce_q8(tp_comm, &desc, stream)?;
        } else {
            ops_comm::all_reduce(
                tp_comm,
                share.into(),
                share,
                (num_tokens as usize) * (self.hidden_size as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        if let Some(p) = &self.layer_profiler {
            p.record_span(ProfileBucket::MlaAr, t_ar, stream);
        }
        Ok(())
    }

    /// Adds up the cards' shares of the output of `moe`. Returns true when the sum is FP32 in
    /// `d_block_out_fp32`, false when it is FP16 in `d_block_out_fp16` (three cards).
    pub(super) fn sum_experts(
        &self,
        comm: Option<&Comm>,
        moe: &MoeWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if self.tp_size <= 1 {
            return Ok(true);
        }
        let hidden_elems = (num_tokens as usize) * (self.hidden_size as usize);
        let t_ar = self.layer_profiler.as_ref().and_then(|p| p.mark(stream));
        let tp_comm = require_comm(comm, "DeepSeek-V4.1 MoE all_reduce")?;
        let share = self.block_out_fp32_rows();
        let to_fp16 = self.tp_size == 3 && tp_comm.has_nvlink_p2p();
        if self.sums_in_8_bits(comm) {
            let (part, more) = if self.sum_adds_shared(comm, moe) {
                (
                    self.d_moe_out_fp32.as_ptr(),
                    self.d_shared_out_fp16.as_ptr(),
                )
            } else {
                (share.as_ptr(), ptr::null())
            };
            let desc = ops_comm::OnecatCommSumDesc {
                part,
                more,
                out: self.block_out_fp16_rows().as_mut_ptr(),
                num_tokens,
                hidden_size: self.hidden_size,
                part_fp32: true,
            };
            ops_comm::all_reduce_q8(tp_comm, &desc, stream)?;
        } else if to_fp16 {
            ops_comm::all_reduce_ex(
                tp_comm,
                share.into(),
                self.block_out_fp16_rows(),
                hidden_elems,
                OnecatDtype::ONECAT_DTYPE_FP16,
                ops_comm::ONECAT_COMM_AR_FLAG_FAST_RING
                    | ops_comm::ONECAT_COMM_AR_FLAG_FP32_TO_FP16,
                stream,
            )?;
        } else {
            ops_comm::all_reduce(
                tp_comm,
                share.into(),
                share,
                hidden_elems,
                OnecatDtype::ONECAT_DTYPE_FP32,
                stream,
            )?;
        }
        if let Some(p) = &self.layer_profiler {
            p.record_span(ProfileBucket::MoeAr, t_ar, stream);
        }
        Ok(!to_fp16)
    }
}
