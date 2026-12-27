// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The residual stream between two pipeline stages: rank 0 sends and receives it, the
// other ranks of a stage get it from their rank 0.

use anyhow::{Context, Result, ensure};
use r80_ops::comm as ops_comm;
use r80_ops::mem as ops_mem;
use r80_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use crate::blocks::{StageSender, require_comm};
use crate::deepseek_v41::{PP_ASYNC_MAX_TOKENS, PP_RING_SLOTS, PipelineStageConfig};

pub(crate) struct StageLink {
    rank: usize,
    tp_size: usize,
    row_bytes: usize,
    recv_comm: Option<Comm>,
    recv_peer: i32,
    next: Option<Box<dyn StageSender>>,
    /// The engine moves the data around the forward pass instead of the pass itself.
    pub(crate) external: bool,
    receives: bool,
    sends: bool,
    received: DeviceBuffer,
    outgoing: DeviceBuffer,
    recv_ring: [DeviceBuffer; PP_RING_SLOTS],
    send_ring: [DeviceBuffer; PP_RING_SLOTS],
}

impl StageLink {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        sess: &Session,
        cfg: Option<PipelineStageConfig>,
        rank: usize,
        tp_size: usize,
        hidden: usize,
        max_tokens: usize,
        is_first: bool,
        is_last: bool,
        stream: OnecatStream,
    ) -> Result<Self> {
        let row_bytes = hidden * 2;
        let (recv_comm, recv_peer, next) = match cfg {
            Some(c) => (c.pp_recv_comm, c.pp_recv_peer, c.pp_send),
            None => (None, -1, None),
        };
        let rows =
            |on: bool, n: usize| sess.alloc_zeroed(if on { n * row_bytes } else { 0 }, stream);
        let (receives, sends) = (!is_first, !is_last);
        let slot = PP_ASYNC_MAX_TOKENS.min(max_tokens);
        let lead = rank == 0;
        Ok(Self {
            rank,
            tp_size,
            row_bytes,
            recv_comm,
            recv_peer,
            next,
            external: false,
            receives,
            sends,
            received: rows(receives, max_tokens)?,
            outgoing: rows(sends, max_tokens)?,
            recv_ring: [rows(receives && lead, slot)?, rows(receives && lead, slot)?],
            send_ring: [rows(sends && lead, slot)?, rows(sends && lead, slot)?],
        })
    }

    /// Stands in for the stage before this one.
    #[cfg(test)]
    pub(super) fn set_received(&self, rows: &[u16], stream: OnecatStream) -> Result<()> {
        Ok(self.received.copy_from_host_slice(rows, stream)?)
    }

    fn bytes(&self, tokens: i32) -> usize {
        usize::try_from(tokens).unwrap_or(0) * self.row_bytes
    }

    pub(crate) fn recv_bytes_per_token(&self) -> usize {
        if self.receives { self.row_bytes } else { 0 }
    }

    pub(crate) fn send_bytes(&self, tokens: i32) -> usize {
        if self.sends { self.bytes(tokens) } else { 0 }
    }

    pub(crate) fn recv_ring_ptrs(&self) -> ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize) {
        (
            [
                DeviceMutPtr::from_buf(&self.recv_ring[0]),
                DeviceMutPtr::from_buf(&self.recv_ring[1]),
            ],
            DeviceMutPtr::from_buf(&self.received),
            self.recv_ring[0].len(),
        )
    }

    /// Takes a step that arrived in a ring slot to the buffer that captured steps read.
    pub(crate) fn recv_slot_to_graph(
        &self,
        slot: usize,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let bytes = self.bytes(tokens);
        let ring = &self.recv_ring[slot % PP_RING_SLOTS];
        if !self.receives || self.rank != 0 || bytes == 0 {
            return Ok(());
        }
        ensure!(
            bytes <= ring.len(),
            "a step of {tokens} tokens in a ring slot"
        );
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&self.received),
            DevicePtr::from_buf(ring),
            bytes,
            stream,
        )
    }

    /// `false` if the step does not fit a ring slot or this rank does not send.
    pub(crate) fn graph_to_send_slot(
        &self,
        slot: usize,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let bytes = self.bytes(tokens);
        let ring = &self.send_ring[slot % PP_RING_SLOTS];
        if !self.sends || bytes == 0 || bytes > ring.len() {
            return Ok(false);
        }
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(ring),
            DevicePtr::from_buf(&self.outgoing),
            bytes,
            stream,
        )?;
        Ok(true)
    }

    pub(crate) fn broadcast_received(
        &self,
        tp_comm: Option<&Comm>,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let bytes = self.bytes(tokens);
        if !self.receives || self.tp_size <= 1 || bytes == 0 {
            return Ok(());
        }
        let comm = require_comm(tp_comm, "GLM-5.4 stage input")?;
        let received = DeviceMutPtr::from_buf(&self.received);
        ops_comm::broadcast(comm, received, bytes, 0, stream)
    }

    fn send(&self, from: &DeviceBuffer, tokens: i32, stream: OnecatStream) -> Result<()> {
        let bytes = self.bytes(tokens);
        if !self.sends || self.rank != 0 || bytes == 0 {
            return Ok(());
        }
        let next = self.next.as_ref().context("no link to the next stage")?;
        next.send(DevicePtr::from_buf(from), bytes, stream)
    }

    pub(crate) fn send_slot(&self, slot: usize, tokens: i32, stream: OnecatStream) -> Result<()> {
        self.send(&self.send_ring[slot % PP_RING_SLOTS], tokens, stream)
    }

    pub(crate) fn send_outgoing(&self, tokens: i32, stream: OnecatStream) -> Result<()> {
        self.send(&self.outgoing, tokens, stream)
    }

    /// Fills the residual stream with what the stage before this one sent.
    pub(super) fn load(
        &self,
        residual: &DeviceBuffer,
        tp_comm: Option<&Comm>,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let bytes = self.bytes(tokens);
        if !self.external {
            if self.rank == 0 {
                let comm = self
                    .recv_comm
                    .as_ref()
                    .context("no link to the stage before")?;
                let received = DeviceMutPtr::from_buf(&self.received);
                ops_comm::recv(comm, received, bytes, self.recv_peer, stream)?;
            }
            self.broadcast_received(tp_comm, tokens, stream)?;
        }
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(residual),
            DevicePtr::from_buf(&self.received),
            bytes,
            stream,
        )
    }

    /// Hands the residual stream to the next stage.
    pub(super) fn store(
        &self,
        residual: &DeviceBuffer,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.rank != 0 {
            return Ok(());
        }
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&self.outgoing),
            DevicePtr::from_buf(residual),
            self.bytes(tokens),
            stream,
        )?;
        if self.external {
            Ok(())
        } else {
            self.send_outgoing(tokens, stream)
        }
    }
}
