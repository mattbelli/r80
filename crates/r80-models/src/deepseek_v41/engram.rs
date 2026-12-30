// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GPU Engram weights loader, decode, FP8 wkv & FP32 gate.

use std::path::Path;
use std::ptr;

use anyhow::Result;
use r80_ops::comm as ops_comm;
use r80_ops::linear as ops_linear;
use r80_ops::mhc as ops_mhc;
use r80_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp8Desc,
    OnecatNgramGateDesc, OnecatQuantLayout, OnecatStream, Session,
};

use crate::StepInput;
use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::engram_host::wait_engram_ticket_and_upload;
use super::types::{DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES, DSV41_RMS_EPS};
use r80_weights::{SafetensorsSource, WeightSource};

pub(super) struct EngramGpuWeights {
    pub(super) channel: usize,
    pub(super) row_bias: i32,
    pub(super) q_weight_fp32: DeviceBuffer,   // [4, H] FP32
    pub(super) k_weight_fp32: DeviceBuffer,   // [4, H] FP32
    pub(super) wkv_codes_fp8: DeviceBuffer,   // [local_cols, 6144] FP8 E4M3 (prepacked to QPN8)
    pub(super) wkv_scales_fp32: DeviceBuffer, // [local_cols/32, 192] FP32
    pub(super) local_cols: i32,               // 5*H / tp_size = 6400
    pub(super) wkv_qpn8: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_engram_gpu_weights(
    sess: &Session,
    small_path: &Path,
    layer_id: usize,
    channel: usize,
    row_bias: i32,
    rank: usize,
    tp_size: usize,
    hidden_size: usize,
    stream: OnecatStream,
) -> Result<EngramGpuWeights> {
    let sf = SafetensorsSource::open(small_path)?;
    let prefix = format!("layers.{layer_id}.engram");

    let bf16_to_f32 = |raw: &[u8]| -> Vec<f32> {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]) as u32;
                f32::from_bits(bits << 16)
            })
            .collect()
    };

    let q_f32 = bf16_to_f32(&sf.read_tensor_vec(&format!("{prefix}.q_weight"))?);
    let k_f32 = bf16_to_f32(&sf.read_tensor_vec(&format!("{prefix}.k_weight"))?);
    anyhow::ensure!(
        q_f32.len() == 4 * hidden_size && k_f32.len() == q_f32.len(),
        "invalid {prefix} gate shape"
    );
    let q_weight_fp32 = sess.alloc_buffer(q_f32.len() * 4)?;
    let k_weight_fp32 = sess.alloc_buffer(k_f32.len() * 4)?;
    q_weight_fp32.copy_from_host_slice(&q_f32, stream)?;
    k_weight_fp32.copy_from_host_slice(&k_f32, stream)?;

    let total_cols = 5 * hidden_size; // 25600
    let total_sn = total_cols / 32; // 800
    let local_sn = total_sn.div_ceil(tp_size); // 200 @ TP=4, 267 @ TP=3
    let local_cols = local_sn * 32; // 6400 @ TP=4, 8544 @ TP=3
    let row_start = rank * local_cols;
    let take_rows = total_cols.saturating_sub(row_start).min(local_cols);
    let mut w_bytes = if take_rows > 0 {
        sf.read_row_slice(&format!("{prefix}.wkv.weight"), row_start, take_rows)?
    } else {
        Vec::new()
    };
    anyhow::ensure!(
        w_bytes.len() == take_rows * 6144,
        "invalid {prefix} wkv weight shape"
    );
    w_bytes.resize(local_cols * 6144, 0u8);
    let wkv_codes_fp8 = sess.alloc_buffer(w_bytes.len())?;
    wkv_codes_fp8.copy_from_host_slice(&w_bytes, stream)?;

    let sn_start = rank * local_sn;
    let take_sn = total_sn.saturating_sub(sn_start).min(local_sn);
    let s_u8 = if take_sn > 0 {
        sf.read_row_slice(&format!("{prefix}.wkv.scale"), sn_start, take_sn)?
    } else {
        Vec::new()
    };
    anyhow::ensure!(
        s_u8.len() == take_sn * 192,
        "invalid {prefix} wkv scale shape"
    );
    let mut s_f32: Vec<f32> = s_u8
        .into_iter()
        .map(|b| {
            if b == 255 {
                f32::NAN
            } else {
                let shifted = (b as i32) - row_bias;
                if shifted <= 0 {
                    f32::from_bits(0x0040_0000) * 2.0f32.powi(shifted)
                } else {
                    f32::from_bits((shifted as u32) << 23)
                }
            }
        })
        .collect();
    s_f32.resize(local_sn * 192, 1.0f32);
    let wkv_scales_fp32 = sess.alloc_buffer(s_f32.len() * 4)?;
    wkv_scales_fp32.copy_from_host_slice(&s_f32, stream)?;

    Ok(EngramGpuWeights {
        channel,
        row_bias,
        q_weight_fp32,
        k_weight_fp32,
        wkv_codes_fp8,
        wkv_scales_fp32,
        local_cols: local_cols as i32,
        wkv_qpn8: false,
    })
}

impl DeepseekV41Rank {
    pub(super) fn prepare_engram_rows(
        &self,
        input: &StepInput,
        padded_tokens: usize,
        async_bg: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        for channel in &self.engram_channels {
            // Reclaim finished pinned DMA buffers before acquiring the next step's pinned slot.
            channel.dma_ring.drain_ready()?;
            let ticket = channel.host.start_fetch_for_step(
                self.rank,
                self.tp_size,
                input,
                padded_tokens,
                async_bg,
            )?;
            let mut pending = channel
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?;
            if async_bg {
                *pending = Some(ticket);
            } else {
                wait_engram_ticket_and_upload(&ticket, &channel.raw, &channel.dma_ring, stream)?;
                *pending = None;
            }
        }
        Ok(())
    }

    /// Completes any background Engram fetch queued by `prepare_*_async_engram` and enqueues
    /// the pinned H2D upload into `channel.raw` on `stream` (must run before `graph_cache.launch`).
    pub fn finish_engram_upload(&self, stream: OnecatStream) -> Result<()> {
        for channel in &self.engram_channels {
            let pending = channel
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?
                .take();
            if let Some(ticket) = pending {
                wait_engram_ticket_and_upload(&ticket, &channel.raw, &channel.dma_ring, stream)?;
            }
        }
        Ok(())
    }

    pub(super) fn run_engram(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        engram: &EngramGpuWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let channel = &self.engram_channels[engram.channel];
        let pending = channel
            .pending
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?
            .take();
        if let Some(ticket) = pending {
            wait_engram_ticket_and_upload(&ticket, &channel.raw, &channel.dma_ring, stream)?;
        }
        let num_rows = num_tokens * (DSV41_ENGRAM_HEADS as i32);
        ops_mhc::ngram_embed_decode_rows_fp16(
            self.row_ptr(&channel.raw, DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES, 0),
            DeviceMutPtr::from_buf(&self.d_q_full),
            num_rows,
            engram.row_bias,
            stream,
        )?;

        let wkv_layout = if engram.wkv_qpn8 {
            OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8
        } else {
            OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
        };
        let wkv_desc = OnecatGemmFp8Desc {
            input: self.d_q_full.as_ptr(),
            weight_codes: engram.wkv_codes_fp8.as_ptr(),
            weight_scales: engram.wkv_scales_fp32.as_ptr(),
            bias: ptr::null(),
            output: self.d_attn_out.as_mut_ptr(),
            workspace: self.d_workspace.as_mut_ptr(),
            workspace_bytes: self.d_workspace.len(),
            m: num_tokens,
            n: engram.local_cols,
            k: 6144,
            block_n: 32,
            block_k: 32,
            layout: wkv_layout,
        };
        ops_linear::gemm_fp8(sess, &wkv_desc, stream)?;

        let total = num_tokens as usize;
        let local_cols = engram.local_cols as usize;
        let row_bytes = ops_mhc::ngram_gate_exchange_bytes(self.hidden_size as usize);
        // Decode steps fit the small buffer; prompt chunks borrow the workspace.
        let borrow = total > self.engram_exchange_rows && self.d_workspace.len() >= row_bytes;
        let (exchange, max_rows) = if borrow {
            (&self.d_workspace, self.d_workspace.len() / row_bytes)
        } else {
            (&self.d_engram_exchange, self.engram_exchange_rows)
        };

        let run_gate_span = |range_start: usize, range_end: usize| -> Result<()> {
            let mut start = range_start;
            while start < range_end {
                let rows = (range_end - start).min(max_rows);
                let hidden_ptr = self.row_mut(&self.d_hidden_fp32, self.hidden_row_bytes(), start);
                let mut desc = OnecatNgramGateDesc {
                    key: DevicePtr::from_buf_offset(&self.d_attn_out, start * local_cols * 2)
                        .as_ptr(),
                    q_weight_fp32: DevicePtr::from_buf(&engram.q_weight_fp32).as_typed_ptr::<f32>(),
                    k_weight_fp32: DevicePtr::from_buf(&engram.k_weight_fp32).as_typed_ptr::<f32>(),
                    hidden_inout_fp32: hidden_ptr.as_typed_mut_ptr::<f32>(),
                    out_gated: exchange.as_mut_ptr(),
                    num_tokens: rows as i32,
                    hidden_size: self.hidden_size,
                    first_col: self.rank as i32 * engram.local_cols,
                    local_cols: engram.local_cols,
                    eps: DSV41_RMS_EPS,
                    ..Default::default()
                };
                ops_mhc::ngram_embed_gate_sums_fp32(&desc, stream)?;
                if self.tp_size > 1 {
                    let tp_comm = require_comm(comm, "DeepSeek-V4.1 Engram gate all_reduce")?;
                    let val_start = 4 * (self.hidden_size as usize);
                    let val_end = 5 * (self.hidden_size as usize);
                    let val_owner = val_start / local_cols;
                    let single_val_owner =
                        val_owner < self.tp_size && (val_owner + 1) * local_cols >= val_end;
                    if rows > 64 && single_val_owner {
                        // On prefill, the 4 key sums are only 64 B/row while one rank owns all
                        // 5,120 value columns (10,240 B/row): broadcast the value bit-exactly
                        // instead of running a full 3-rank Ring AllReduce over zeros.
                        let sum_bytes = rows * ops_mhc::NGRAM_GATE_SUM_BYTES;
                        let val_bytes = rows * (self.hidden_size as usize) * 2;
                        self.halves.exchange_inside(stream, |stream| {
                            ops_comm::all_reduce(
                                tp_comm,
                                DevicePtr::from_buf(exchange),
                                DeviceMutPtr::from_buf(exchange),
                                sum_bytes / 4,
                                OnecatDtype::ONECAT_DTYPE_FP32,
                                stream,
                            )?;
                            ops_comm::broadcast(
                                tp_comm,
                                DeviceMutPtr::from_buf_offset(exchange, sum_bytes),
                                val_bytes,
                                val_owner as i32,
                                stream,
                            )
                        })?;
                    } else {
                        self.halves.exchange_inside(stream, |stream| {
                            ops_comm::all_reduce(
                                tp_comm,
                                DevicePtr::from_buf(exchange),
                                DeviceMutPtr::from_buf(exchange),
                                rows * row_bytes / 4,
                                OnecatDtype::ONECAT_DTYPE_FP32,
                                stream,
                            )
                        })?;
                    }
                }
                desc.key = exchange.as_ptr();
                ops_mhc::ngram_embed_gate_fp32(&desc, stream)?;
                start += rows;
            }
            Ok(())
        };

        if self.image_runs().is_empty() {
            run_gate_span(0, total)?;
        } else {
            // DeepSeek-V4.1 vision contract: image token spans receive gate = 0 (skip gate completely).
            for &(run_start, run_len, is_img) in self.image_runs() {
                if is_img || run_len <= 0 || run_start >= num_tokens {
                    continue;
                }
                let rs = run_start as usize;
                let re = ((run_start + run_len).min(num_tokens)) as usize;
                run_gate_span(rs, re)?;
            }
        }
        Ok(())
    }
}
