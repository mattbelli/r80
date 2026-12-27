// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — How rank 0 of a pipeline stage hands its output to the next stage.

use anyhow::Result;
use r80_ops::comm as ops_comm;
use r80_ops::{Comm, DevicePtr, OnecatStream};

/// Takes a stage's output to the next stage, messages in the order of the calls. Work that `stream`
/// gets after a call may overwrite what was sent.
pub trait StageSender: Send {
    fn send(&self, from: DevicePtr, bytes: usize, stream: OnecatStream) -> Result<()>;
}

/// Over a NCCL communicator that both stages belong to.
pub struct NcclSender {
    pub comm: Comm,
    pub peer: i32,
}

impl StageSender for NcclSender {
    fn send(&self, from: DevicePtr, bytes: usize, stream: OnecatStream) -> Result<()> {
        ops_comm::send(&self.comm, from, bytes, self.peer, stream)
    }
}
