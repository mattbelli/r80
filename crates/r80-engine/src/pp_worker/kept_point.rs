// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Restart points behind words that a stage has read or written some steps ago.
//
// A later prompt can go on where an earlier one ended only if the state at that place was kept. Two places are worth it:
// the last whole block of a prompt, and that of an answer, because the next turn of a conversation repeats both. No step
// ends there by itself. The rows before them are still in the slot when the step is over, so the scheduler lets them be
// kept then (`scheduler::kept_points`), as a command of its own that every card gets behind the step.
//
// Some rows of an answer lie in the blocks of drafts at that time (`SpecSlotState::staged_blocks`), so the command also
// brings those to the blocks that the conversation keeps.

use anyhow::{Result, bail};
use r80_models::PpStageRunner;
use r80_ops::{Comm, OnecatStream};

use super::PpCoordinator;
use super::wire::{TAG_KEPT_POINT, WireReader, WireWriter, write_frame};
use crate::scheduler::PointToKeep;

/// What every card does to keep a point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct KeptPoint {
    /// The active slot, and the kept one for the state behind word `end`.
    slots: (i32, i32),
    end: usize,
    /// Blocks with rows of drafts that hold, and where they belong.
    from: Vec<i32>,
    to: Vec<i32>,
}

impl KeptPoint {
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut w = WireWriter::with_capacity(16 + 8 * self.from.len());
        w.i32(self.slots.0);
        w.i32(self.slots.1);
        w.u32(self.end as u32);
        w.u32(self.from.len() as u32);
        for (&from, &to) in self.from.iter().zip(&self.to) {
            w.i32(from);
            w.i32(to);
        }
        w.buf
    }

    pub(super) fn decode(buf: &[u8]) -> Result<Self> {
        let mut r = WireReader::new(buf);
        let slots = (r.i32()?, r.i32()?);
        let (end, copies) = (r.u32()? as usize, r.u32()? as usize);
        if r.remaining() != 8 * copies {
            bail!(
                "a point to keep with {copies} blocks in {} bytes",
                buf.len()
            );
        }
        let (mut from, mut to) = (Vec::with_capacity(copies), Vec::with_capacity(copies));
        for _ in 0..copies {
            from.push(r.i32()?);
            to.push(r.i32()?);
        }
        Ok(Self {
            slots,
            end,
            from,
            to,
        })
    }

    /// Queues the copies on one card.
    pub(super) fn run(
        &self,
        runner: &mut PpStageRunner,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.from.is_empty() {
            runner.copy_kv_blocks(comm, &self.from, &self.to, stream)?;
        }
        runner.keep_point(self.slots, self.end, stream)
    }
}

impl PpCoordinator {
    /// Lets every card keep `point`. Comes before the slot is released, and before any other step can take the blocks.
    pub(crate) fn keep_point(&mut self, point: &PointToKeep) -> Result<()> {
        let slot = usize::try_from(point.slot).ok();
        if let Some(state) = slot.and_then(|slot| self.spec_slots.get_mut(slot)) {
            state.drain_ready_copies(
                &point.blocks,
                &mut self.pending_kv_copy_src,
                &mut self.pending_kv_copy_dst,
            );
        }
        let point = KeptPoint {
            slots: (point.slot, point.kept),
            end: point.end,
            from: std::mem::take(&mut self.pending_kv_copy_src),
            to: std::mem::take(&mut self.pending_kv_copy_dst),
        };
        self.draft_cut.interrupted();
        if !self.peer_streams.is_empty() {
            let frame = point.encode();
            for sock in &mut self.peer_streams {
                write_frame(sock, TAG_KEPT_POINT, &frame)?;
            }
        }
        self.stage0_pool.keep_point(point)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_arrive_as_they_were_sent() -> Result<()> {
        let mut point = KeptPoint {
            slots: (3, 37),
            end: 524_272,
            from: vec![41_007, 41_008],
            to: vec![12, 5],
        };
        assert_eq!(KeptPoint::decode(&point.encode())?, point);
        let bytes = point.encode();
        assert!(KeptPoint::decode(&bytes[..bytes.len() - 4]).is_err());
        (point.from, point.to) = (Vec::new(), Vec::new());
        assert_eq!(KeptPoint::decode(&point.encode())?, point);
        Ok(())
    }
}
