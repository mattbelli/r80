// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) dense FFN blocks (pure safe Rust, zero unsafe, zero panic).

use anyhow::Result;
use r80_ops::norm_hc as ops_norm;
use r80_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session, Sm8Act, Sm8Multi,
};

use crate::LinearWeight;

use super::layers::all_reduce_fp16;
use super::m8_pack::{M8_PACKED_MAX_TOKENS, forward_m8_packed, forward_m8_packed_relu2};
use super::types::{Mistral5DenseFfnWeights, Mistral5ExecView};

impl Mistral5ExecView<'_> {
    /// Dense FFN block: clamped ReLU2 `w1`, then the row-sharded `w2` (+ TP AllReduce).
    pub(super) fn forward_dense_ffn(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dense: &Mistral5DenseFfnWeights,
        num_tokens: i32,
        defer_output_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let (ws, ws_b) = (sc.d_workspace.as_mut_ptr(), sc.d_workspace.len());
        if let LinearWeight::Sm8(ref m) = dense.w1 {
            Sm8Multi::new(num_tokens, sh.moe_clamp_limit)
                .segment(
                    DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                    0,
                    sh.dense_inter_local,
                    Sm8Act::ClampedRelu2,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                )?
                .part(DevicePtr::from_buf(&sc.d_norm1), 0, m)?
                .run(sess, stream)?;
        } else if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = dense.w1_m8
        {
            forward_m8_packed_relu2(
                m8,
                DevicePtr::from_buf(&sc.d_norm1),
                DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                num_tokens,
                sh.moe_clamp_limit,
                stream,
            )?;
        } else {
            dense.w1.forward(
                sess,
                sc.d_norm1.as_ptr(),
                sc.d_ffn_inter.as_mut_ptr(),
                num_tokens,
                ws,
                ws_b,
                stream,
            )?;
            ops_norm::clamped_relu2_fp16(
                DevicePtr::from_buf(&sc.d_ffn_inter),
                DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                (num_tokens as i64) * (sh.dense_inter_local as i64),
                sh.moe_clamp_limit,
                stream,
            )?;
        }
        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = dense.w2_m8
        {
            forward_m8_packed(
                m8,
                DevicePtr::from_buf(&sc.d_ffn_inter),
                DeviceMutPtr::from_buf(&sc.d_update),
                num_tokens,
                stream,
            )?;
        } else {
            dense.w2.forward(
                sess,
                sc.d_ffn_inter.as_ptr(),
                sc.d_update.as_mut_ptr(),
                num_tokens,
                ws,
                ws_b,
                stream,
            )?;
        }
        if !defer_output_ar {
            all_reduce_fp16(
                sh.ctx.tp_size,
                comm,
                DeviceMutPtr::from_buf(&sc.d_update),
                (num_tokens as usize) * (sh.ctx.hidden_size as usize),
                "Mistral5 Dense FFN AllReduce",
                stream,
            )?;
        }
        Ok(())
    }
}
