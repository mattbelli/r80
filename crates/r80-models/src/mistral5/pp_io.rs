// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Mistral 5 (NemoChonk) PP=2 stage topology, weight gating & IB stream I/O.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::ffi::c_void;

use anyhow::{Result, bail};
use r80_ops::comm as ops_comm;
use r80_ops::mem as ops_mem;
use r80_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatKvCodec, OnecatStream, Session,
};
use r80_plan::{KvCodecKind, ModelConfig, SM70ExecutionPlan};
use r80_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::{
    LmHeadWeight, StageSender, VocabParallelEmbed, require_comm, resolve_max_batch,
};
use crate::deepseek_v41::{PP_ASYNC_MAX_TOKENS, PP_RING_SLOTS, PipelineStageConfig};

use super::types::{Mistral5BlockSpec, Mistral5Rank};

const KV_COPY_CHUNK: usize = 4096;

#[inline]
pub(super) fn resolve_dsa_kv_codec(kind: KvCodecKind) -> OnecatKvCodec {
    match kind {
        KvCodecKind::Fp8E4m3 => OnecatKvCodec::ONECAT_KV_FP8_E4M3,
        KvCodecKind::Int8PerTokenHead => OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD,
        KvCodecKind::Fp16 | KvCodecKind::Nvfp4Planar | KvCodecKind::Tq4Nc => {
            OnecatKvCodec::ONECAT_KV_FP16
        }
    }
}

#[inline]
pub(super) fn compute_idx_score_stride(graph_max_kv_len: usize, dcp_size: usize) -> usize {
    let max_kv = graph_max_kv_len.max(64).next_multiple_of(64);
    if max_kv <= 262_144 || dcp_size <= 1 {
        return max_kv;
    }
    ((max_kv / dcp_size) + (max_kv / 4) + 2048)
        .max(262_144)
        .min(max_kv)
        .next_multiple_of(64)
}

#[inline]
pub(super) fn dcp_virtual_to_phys_block(
    block_id: usize,
    usable_virtual_blocks: usize,
    dcp_size: usize,
    dcp_rank: usize,
) -> Option<usize> {
    let dcp = dcp_size.max(1);
    (block_id < usable_virtual_blocks && (dcp <= 1 || block_id % dcp == dcp_rank))
        .then_some(block_id / dcp)
}

/// Stage-boundary I/O weights for Mistral 5 (embed on stage 0; readout/norm/lm_head on last stage).
pub(super) struct StageIoWeights {
    pub(super) embed: VocabParallelEmbed,
    pub(super) wide_readout_logit: DevicePtr,
    pub(super) final_norm: DevicePtr,
    pub(super) lm_head_weight: LmHeadWeight,
    pub(super) vocab_local: i32,
    pub(super) vocab_offset: i32,
    pub(super) lm_head_sharded: bool,
}

/// Filters `all_blocks` to the contiguous subset present in `arena` and re-indexes local
/// `gdp_layer_idx` (`0..stage_gdp`) and `dsa_layer_idx` (`0..stage_dsa`).
pub(super) fn select_stage_blocks(
    arena: &WeightArena,
    all_blocks: &[Mistral5BlockSpec],
) -> Result<(Vec<Mistral5BlockSpec>, usize, usize)> {
    let mut present_idx = Vec::new();
    for (idx, b) in all_blocks.iter().enumerate() {
        let key = format!("layers.{}.attention_norm.weight", b.mixer_sublayer);
        if arena.has(&key) {
            present_idx.push(idx);
        }
    }
    let Some(&start_block) = present_idx.first() else {
        bail!("Mistral5Rank: no `layers.*.attention_norm.weight` tensors found in WeightArena");
    };
    let Some(&last_block) = present_idx.last() else {
        bail!("Mistral5Rank: no `layers.*.attention_norm.weight` tensors found in WeightArena");
    };
    let end_block = last_block + 1;
    if end_block - start_block != present_idx.len() {
        bail!("Mistral5Rank: non-contiguous stage blocks {present_idx:?} in WeightArena");
    }
    let mut out = Vec::with_capacity(end_block - start_block);
    let (mut local_gdp, mut local_dsa) = (0usize, 0usize);
    for mut b in all_blocks[start_block..end_block].iter().copied() {
        if b.is_gdp {
            b.gdp_layer_idx = Some(local_gdp);
            local_gdp += 1;
        } else {
            b.dsa_layer_idx = Some(local_dsa);
            local_dsa += 1;
        }
        out.push(b);
    }
    Ok((out, start_block, end_block))
}

/// Loads stage-gated embed (stage 0) and readout/final_norm/lm_head (last stage) weights.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_stage_io_weights(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    is_first_stage: bool,
    is_last_stage: bool,
    stream: OnecatStream,
) -> Result<StageIoWeights> {
    let tp_size = plan.tp_size.max(1);
    let (vocab_size, hidden_size) = (model_cfg.vocab_size as i32, model_cfg.hidden_size as i32);
    let wide_streams = model_cfg.wide_residual_streams.max(1);

    let embed = if is_first_stage {
        let embed_key = [
            "embed_tokens.weight",
            "tok_embeddings.weight",
            "model.embed_tokens.weight",
        ]
        .into_iter()
        .find(|k| arena.has(k))
        .ok_or_else(|| anyhow::anyhow!("Mistral5 missing embedding table in WeightArena"))?;
        let mut emb = VocabParallelEmbed::resolve_from_arena(
            arena,
            embed_key,
            vocab_size,
            hidden_size,
            rank,
            tp_size,
        )?;
        let mtp_cap = if plan.mtp_steps > 0 && is_last_stage {
            plan.mtp_steps.clamp(1, 3)
        } else {
            0
        };
        let max_step_tokens = plan
            .prefill_chunk
            .max(resolve_max_batch(plan).saturating_mul(mtp_cap + 1))
            .max(512);
        emb.alloc_scratch(sess, max_step_tokens, stream)?;
        emb
    } else {
        VocabParallelEmbed::inactive(vocab_size, hidden_size, rank, tp_size)
    };

    if !is_last_stage {
        return Ok(StageIoWeights {
            embed,
            wide_readout_logit: DevicePtr::null(),
            final_norm: DevicePtr::null(),
            lm_head_weight: LmHeadWeight::Inactive,
            vocab_local: 0,
            vocab_offset: 0,
            lm_head_sharded: false,
        });
    }

    let wide_readout_logit = if wide_streams > 1 {
        let (m, p) = arena.get("wide_residual_readout.read_logit")?;
        if m.dtype != OnecatDtype::ONECAT_DTYPE_FP32 {
            bail!("Mistral5 wide_residual_readout.read_logit expected FP32");
        }
        DevicePtr::from_raw(p)
    } else if let Some((m, p)) = arena.get_opt("wide_residual_readout.read_logit") {
        if m.dtype != OnecatDtype::ONECAT_DTYPE_FP32 {
            bail!("Mistral5 wide_residual_readout.read_logit expected FP32");
        }
        DevicePtr::from_raw(p)
    } else {
        DevicePtr::null()
    };

    let final_norm = ["norm.weight", "model.norm.weight"]
        .into_iter()
        .find_map(|k| arena.get_opt(k).map(|(_, p)| DevicePtr::from_raw(p)))
        .ok_or_else(|| anyhow::anyhow!("Mistral5 missing final norm in WeightArena"))?;

    let lm_linear = LinearWeight::resolve_opt(arena, "lm_head")
        .or_else(|| LinearWeight::resolve_opt(arena, "output"));
    let (lm_head_weight, vocab_local, vocab_offset, lm_head_sharded) = if let Some(lw) = lm_linear {
        let (vl, vo, sh) = VocabParallelEmbed::classify_shape(
            i64::from(lw.out_features()),
            vocab_size,
            rank,
            tp_size,
        )?;
        let w = match lw {
            LinearWeight::Fp16 { weight, .. } => LmHeadWeight::RawFp16(weight),
            other => LmHeadWeight::Linear(other),
        };
        (w, vl, vo, sh)
    } else if model_cfg.tie_word_embeddings && !embed.weight_ptr().is_null() {
        (
            LmHeadWeight::RawFp16(embed.weight_ptr()),
            embed.vocab_local(),
            embed.vocab_offset(),
            embed.is_sharded(),
        )
    } else {
        bail!("Mistral5 missing lm_head.weight / output.weight and tie_word_embeddings=false");
    };

    Ok(StageIoWeights {
        embed,
        wide_readout_logit,
        final_norm,
        lm_head_weight,
        vocab_local,
        vocab_offset,
        lm_head_sharded,
    })
}

/// Pipeline-parallel stage state and FP16 wide-residual `d_streams` boundary buffers.
pub(super) struct Mistral5PpState {
    pub(super) pp_stage: usize,
    pub(super) pp_size: usize,
    pub(super) is_first_stage: bool,
    pub(super) is_last_stage: bool,
    pub(super) start_block: usize,
    pub(super) end_block: usize,
    pub(super) bytes_per_token: usize,
    pub(super) pp_recv_comm: Option<Comm>,
    pub(super) pp_recv_peer: i32,
    pub(super) pp_send: Option<Box<dyn StageSender>>,
    pub(super) pp_external_io: bool,
    pub(super) d_pp_recv: DeviceBuffer,
    pub(super) d_pp_send: DeviceBuffer,
    pub(super) d_pp_recv_ring: [DeviceBuffer; PP_RING_SLOTS],
    pub(super) d_pp_send_ring: [DeviceBuffer; PP_RING_SLOTS],
    pub(super) d_kv_copy_src: DeviceBuffer,
    pub(super) d_kv_copy_dst: DeviceBuffer,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn alloc_mistral5_pp_state(
    sess: &Session,
    rank: usize,
    max_step_tokens: usize,
    hidden_size: usize,
    wide_streams: usize,
    start_block: usize,
    end_block: usize,
    total_blocks: usize,
    pp_cfg: Option<PipelineStageConfig>,
    stream: OnecatStream,
) -> Result<Mistral5PpState> {
    let (pp_recv_comm, pp_recv_peer, pp_send, pp_stage, pp_size) = match pp_cfg {
        Some(cfg) => (
            cfg.pp_recv_comm,
            cfg.pp_recv_peer,
            cfg.pp_send,
            cfg.pp_stage,
            cfg.pp_size.max(1),
        ),
        None => (None, 0, None, 0, 1),
    };
    let is_first_stage = start_block == 0;
    let is_last_stage = end_block >= total_blocks;
    let bytes_per_token = wide_streams.max(1) * hidden_size.max(1) * 2;
    let async_toks = PP_ASYNC_MAX_TOKENS.min(max_step_tokens.max(1));

    let d_pp_recv = if !is_first_stage && pp_size > 1 {
        sess.alloc_zeroed(max_step_tokens * bytes_per_token, stream)?
    } else {
        sess.alloc_buffer(0)?
    };
    let d_pp_send = if !is_last_stage && pp_size > 1 {
        sess.alloc_zeroed(max_step_tokens * bytes_per_token, stream)?
    } else {
        sess.alloc_buffer(0)?
    };
    let d_pp_recv_ring = if !is_first_stage && pp_size > 1 && rank == 0 {
        [
            sess.alloc_zeroed(async_toks * bytes_per_token, stream)?,
            sess.alloc_zeroed(async_toks * bytes_per_token, stream)?,
        ]
    } else {
        [sess.alloc_buffer(0)?, sess.alloc_buffer(0)?]
    };
    let d_pp_send_ring = if !is_last_stage && pp_size > 1 && rank == 0 {
        [
            sess.alloc_zeroed(async_toks * bytes_per_token, stream)?,
            sess.alloc_zeroed(async_toks * bytes_per_token, stream)?,
        ]
    } else {
        [sess.alloc_buffer(0)?, sess.alloc_buffer(0)?]
    };
    let (d_kv_copy_src, d_kv_copy_dst) = if pp_size > 1 {
        (
            sess.alloc_zeroed(KV_COPY_CHUNK * 4, stream)?,
            sess.alloc_zeroed(KV_COPY_CHUNK * 4, stream)?,
        )
    } else {
        (sess.alloc_buffer(0)?, sess.alloc_buffer(0)?)
    };

    Ok(Mistral5PpState {
        pp_stage,
        pp_size,
        is_first_stage,
        is_last_stage,
        start_block,
        end_block,
        bytes_per_token,
        pp_recv_comm,
        pp_recv_peer,
        pp_send,
        pp_external_io: false,
        d_pp_recv,
        d_pp_send,
        d_pp_recv_ring,
        d_pp_send_ring,
        d_kv_copy_src,
        d_kv_copy_dst,
    })
}

impl Mistral5PpState {
    pub(super) fn ingress_into_streams(
        &self,
        comm: Option<&Comm>,
        rank: usize,
        tp_size: usize,
        d_streams: &DeviceBuffer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_first_stage || num_tokens <= 0 {
            return Ok(());
        }
        let nbytes = (num_tokens as usize) * self.bytes_per_token;
        if !self.pp_external_io && self.pp_size > 1 {
            if rank == 0 {
                let c = self.pp_recv_comm.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("Mistral5 PP stage {} missing pp_recv_comm", self.pp_stage)
                })?;
                ops_comm::recv(
                    c,
                    DeviceMutPtr::from_buf(&self.d_pp_recv),
                    nbytes,
                    self.pp_recv_peer,
                    stream,
                )?;
            }
            if tp_size > 1 {
                let tp = require_comm(comm, "Mistral5 PP ingress broadcast")?;
                ops_comm::broadcast(
                    tp,
                    DeviceMutPtr::from_buf(&self.d_pp_recv),
                    nbytes,
                    0,
                    stream,
                )?;
            }
        }
        if !self.d_pp_recv.is_empty() {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(d_streams),
                DevicePtr::from_buf(&self.d_pp_recv),
                nbytes,
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn egress_from_streams(
        &self,
        rank: usize,
        d_streams: &DeviceBuffer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_last_stage || num_tokens <= 0 {
            return Ok(());
        }
        let nbytes = (num_tokens as usize) * self.bytes_per_token;
        if !self.d_pp_send.is_empty() {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_pp_send),
                DevicePtr::from_buf(d_streams),
                nbytes,
                stream,
            )?;
        }
        if !self.pp_external_io && self.pp_size > 1 && rank == 0 {
            let next = self.pp_send.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Mistral5 PP stage {} missing its link", self.pp_stage)
            })?;
            next.send(DevicePtr::from_buf(&self.d_pp_send), nbytes, stream)?;
        }
        Ok(())
    }
}

impl Mistral5Rank {
    pub fn set_pp_external_io(&mut self, enabled: bool) {
        self.pp.pp_external_io = enabled;
    }

    #[inline]
    pub fn stage_layer_range(&self) -> (usize, usize) {
        (self.pp.start_block, self.pp.end_block)
    }

    #[inline]
    pub fn is_first_stage(&self) -> bool {
        self.pp.is_first_stage
    }

    #[inline]
    pub fn is_last_stage(&self) -> bool {
        self.pp.is_last_stage
    }

    #[inline]
    pub fn max_batch_cap(&self) -> usize {
        self.max_batch
    }

    #[inline]
    pub fn has_vision_tower(&self) -> bool {
        self.vision.has_vision()
    }

    #[inline]
    pub fn lm_head_max_full_logit_rows(&self) -> usize {
        self.lm_head.max_full_logit_rows()
    }

    pub fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head
            .gather_full_logits_range(comm, row_start, num_rows, stream)
    }

    #[inline]
    pub fn pp_recv_bytes_per_token(&self) -> usize {
        if self.pp.is_first_stage || self.pp.pp_size <= 1 {
            0
        } else {
            self.pp.bytes_per_token
        }
    }

    #[inline]
    pub fn pp_recv_nbytes(&self, num_tokens: i32) -> usize {
        if num_tokens <= 0 {
            0
        } else {
            (num_tokens as usize) * self.pp_recv_bytes_per_token()
        }
    }

    #[inline]
    pub fn pp_send_nbytes(&self, num_tokens: i32) -> usize {
        if self.pp.is_last_stage || self.pp.pp_size <= 1 || num_tokens <= 0 {
            0
        } else {
            (num_tokens as usize) * self.pp.bytes_per_token
        }
    }

    #[inline]
    pub fn pp_recv_ring_ptrs(&self) -> ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize) {
        let slot_bytes = self.pp.d_pp_recv_ring[0]
            .len()
            .min(self.pp.d_pp_recv_ring[1].len());
        (
            [
                DeviceMutPtr::from_buf(&self.pp.d_pp_recv_ring[0]),
                DeviceMutPtr::from_buf(&self.pp.d_pp_recv_ring[1]),
            ],
            DeviceMutPtr::from_buf(&self.pp.d_pp_recv),
            slot_bytes,
        )
    }

    pub fn pp_stage_recv_slot_to_graph(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pp.is_first_stage
            || self.pp.pp_size <= 1
            || num_tokens <= 0
            || self.shared.ctx.rank != 0
        {
            return Ok(());
        }
        let nbytes = self.pp_recv_nbytes(num_tokens);
        let ring_buf = &self.pp.d_pp_recv_ring[slot & 1];
        if nbytes == 0 || nbytes > ring_buf.len() || nbytes > self.pp.d_pp_recv.len() {
            return Ok(());
        }
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&self.pp.d_pp_recv),
            DevicePtr::from_buf(ring_buf),
            nbytes,
            stream,
        )
    }

    pub fn pp_stage_graph_to_send_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if self.pp.is_last_stage
            || self.pp.pp_size <= 1
            || num_tokens <= 0
            || self.shared.ctx.rank != 0
        {
            return Ok(false);
        }
        let nbytes = self.pp_send_nbytes(num_tokens);
        let ring_buf = &self.pp.d_pp_send_ring[slot & 1];
        if nbytes == 0 || nbytes > ring_buf.len() || nbytes > self.pp.d_pp_send.len() {
            return Ok(false);
        }
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(ring_buf),
            DevicePtr::from_buf(&self.pp.d_pp_send),
            nbytes,
            stream,
        )?;
        Ok(true)
    }

    pub fn pp_broadcast_recv_tp(
        &mut self,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pp.is_first_stage
            || self.pp.pp_size <= 1
            || num_tokens <= 0
            || self.shared.ctx.tp_size <= 1
        {
            return Ok(());
        }
        let nbytes = self.pp_recv_nbytes(num_tokens);
        let tp = require_comm(tp_comm, "Mistral5 PP broadcast_recv_tp")?;
        ops_comm::broadcast(
            tp,
            DeviceMutPtr::from_buf(&self.pp.d_pp_recv),
            nbytes,
            0,
            stream,
        )
    }

    pub fn pp_send_ib_rank0_slot(
        &self,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pp.is_last_stage
            || self.pp.pp_size <= 1
            || num_tokens <= 0
            || self.shared.ctx.rank != 0
        {
            return Ok(());
        }
        let nbytes = self.pp_send_nbytes(num_tokens);
        let next = self.pp.pp_send.as_ref().ok_or_else(|| {
            anyhow::anyhow!("Mistral5 PP stage {} missing its link", self.pp.pp_stage)
        })?;
        next.send(
            DevicePtr::from_buf(&self.pp.d_pp_send_ring[slot & 1]),
            nbytes,
            stream,
        )
    }

    pub fn pp_send_after_forward(&mut self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        if self.pp.is_last_stage
            || self.pp.pp_size <= 1
            || num_tokens <= 0
            || self.shared.ctx.rank != 0
        {
            return Ok(());
        }
        let nbytes = self.pp_send_nbytes(num_tokens);
        let next = self.pp.pp_send.as_ref().ok_or_else(|| {
            anyhow::anyhow!("Mistral5 PP stage {} missing its link", self.pp.pp_stage)
        })?;
        next.send(DevicePtr::from_buf(&self.pp.d_pp_send), nbytes, stream)
    }

    /// Host-slice KV block copy wrapper used by `pp_worker` (chunks through pre-allocated staging).
    pub fn copy_kv_blocks_host(
        &self,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let total = src_blocks.len().min(dst_blocks.len());
        if total == 0 || self.pp.d_kv_copy_src.is_empty() {
            return Ok(());
        }
        let mut off = 0usize;
        while off < total {
            let take = (total - off).min(KV_COPY_CHUNK);
            self.pp
                .d_kv_copy_src
                .copy_from_host_slice(&src_blocks[off..off + take], stream)?;
            self.pp
                .d_kv_copy_dst
                .copy_from_host_slice(&dst_blocks[off..off + take], stream)?;
            self.copy_kv_blocks(
                DevicePtr::from_buf(&self.pp.d_kv_copy_src),
                DevicePtr::from_buf(&self.pp.d_kv_copy_dst),
                take as i32,
                stream,
            )?;
            if off + take < total {
                ops_mem::stream_sync(stream)?;
            }
            off += take;
        }
        Ok(())
    }
}
