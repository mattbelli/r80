// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — CPU RAM tier of one card: context blocks and prefix snapshots on their way out
// and back.
//
// The scheduler decides what moves (`r80_kv::PagedKvPool::enable_host_tier`). Its moves reach
// every card as a command of their own, ahead of the step that needs the room or the data, so they
// take effect even when that step ends up doing nothing. On the card they run on their own stream:
//
//   compute stream:  ... last step | steps |                        | wait back | next step ...
//   copy stream:                   | wait steps | out | wait out | back |
//
// "Out" comes first because data coming back lands where something was just saved from. What a model
// calls the same on all cards of a stage is in RAM only once: every card saves its part of it, and all
// of them load all of it. So the copies back wait for what every card saves, and the next step on any
// card waits for the copies of all. Copies out can go to blocks in RAM that steps wrote to, and every
// card writes there, so they wait for the last step of all cards. The stages of a pipeline take moves and
// steps in the same order, so what holds for one stage holds for all.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use r80_kv::{
    HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCachePrefetchOp, HostTierSize, LENT_BLOCKS,
};
use r80_models::PpStageRunner;
use r80_models::blocks::host_slab::{HostSlab, RecordRun, join_neighbours, ram_per_card};
use r80_models::blocks::meeting::Seat;
use r80_ops::mem as ops_mem;
use r80_ops::{Event, OnecatStream, Session, Stream};
use r80_plan::SM70ExecutionPlan;
use tracing::{info, warn};

use super::wire::{WireReader, WireWriter};
use crate::engine::types::hicache_per_rank_bytes;

/// CPU RAM that stays free for the rest of the machine, page cache included: this much, or a
/// quarter of a small machine.
const SPARE_HOST_BYTES: usize = 12 << 30;
const SPARE_HOST_SHARE: usize = 4;
/// Stands for "none" on the wire.
const NONE: u32 = u32::MAX;

/// What the next step moves between the cards and CPU RAM.
#[derive(Debug, Default)]
pub(crate) struct HostMoves {
    pub(crate) out: Vec<HiCacheEvictOp>,
    pub(crate) back: Vec<HiCachePrefetchOp>,
}

impl HostMoves {
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut w = WireWriter::with_capacity(8 + 16 * (self.out.len() + self.back.len()));
        let word = |v: usize| u32::try_from(v).unwrap_or(NONE);
        w.u32(self.out.len() as u32);
        let out = self.out.iter().map(|op| {
            let slots = (op.gdn_snapshot_slot, op.host_snapshot_slot);
            (op.l1_block_id, op.l2_slot_id, slots)
        });
        let back = self.back.iter().map(|op| {
            let slots = (op.dst_gdn_snapshot_slot, op.host_snapshot_slot);
            (op.dst_l1_block_id, op.l2_slot_id, slots)
        });
        for (block, host, (slot, place)) in out.chain(back) {
            w.u32(word(block));
            w.u32(word(host));
            w.u32(slot.map_or(NONE, word));
            w.u32(place.map_or(NONE, word));
        }
        w.buf
    }

    pub(super) fn decode(buf: &[u8]) -> Result<Self> {
        let mut r = WireReader::new(buf);
        let outgoing = r.u32()? as usize;
        let total = r.remaining() / 16;
        if outgoing > total || !r.remaining().is_multiple_of(16) {
            bail!("a list of {outgoing} moves in {} bytes", buf.len());
        }
        let id = |v: u32| {
            if v == NONE {
                HICACHE_SKIP_KV_EVICT_L1_BLOCK
            } else {
                v as usize
            }
        };
        let slot = |v: u32| (v != NONE).then_some(v as usize);
        let mut moves = Self::default();
        for n in 0..total {
            let (block, host) = (id(r.u32()?), id(r.u32()?));
            let (state, place) = (slot(r.u32()?), slot(r.u32()?));
            // The hash is the scheduler's affair.
            if n < outgoing {
                moves.out.push(HiCacheEvictOp {
                    block_hash: 0,
                    l1_block_id: block,
                    l2_slot_id: host,
                    gdn_snapshot_slot: state,
                    host_snapshot_slot: place,
                });
            } else {
                moves.back.push(HiCachePrefetchOp {
                    block_hash: 0,
                    l2_slot_id: host,
                    dst_l1_block_id: block,
                    dst_gdn_snapshot_slot: state,
                    host_snapshot_slot: place,
                });
            }
        }
        Ok(moves)
    }
}

/// `(record on the card, record in RAM)` pairs of blocks and snapshots, in order.
#[derive(Debug, Default, PartialEq, Eq)]
struct RecordMoves {
    blocks: Vec<(usize, usize)>,
    snapshots: Vec<(usize, usize)>,
}

impl RecordMoves {
    fn out(ops: &[HiCacheEvictOp], shards: (usize, usize)) -> Result<Self> {
        let mut moves = Self::default();
        for op in ops {
            match (op.host_snapshot_slot, op.gdn_snapshot_slot) {
                (Some(host), Some(slot)) => moves.snapshots.push((slot, host)),
                (None, None) => moves.add_block(op.l1_block_id, op.l2_slot_id, shards),
                _ => bail!("{op:?} mixes a block with a snapshot"),
            }
        }
        Ok(moves)
    }

    fn back(ops: &[HiCachePrefetchOp], shards: (usize, usize)) -> Result<Self> {
        let mut moves = Self::default();
        for op in ops {
            match (op.host_snapshot_slot, op.dst_gdn_snapshot_slot) {
                (Some(host), Some(slot)) => moves.snapshots.push((slot, host)),
                (None, None) => moves.add_block(op.dst_l1_block_id, op.l2_slot_id, shards),
                _ => bail!("{op:?} mixes a block with a snapshot"),
            }
        }
        Ok(moves)
    }

    fn add_block(&mut self, block: usize, host: usize, (cards, card): (usize, usize)) {
        if block % cards == card {
            self.blocks.push((block / cards, host));
        }
    }
}

fn is_lent(place: usize) -> bool {
    place >= LENT_BLOCKS
}

/// `run` with the numbers of the blocks that stand in for RAM, if its places are lent ones.
fn lent(run: RecordRun) -> Option<RecordRun> {
    let host = run.host.checked_sub(LENT_BLOCKS)?;
    Some(RecordRun { host, ..run })
}

pub(super) struct StageHostTier {
    size: HostTierSize,
    blocks: HostSlab,
    snapshots: HostSlab,
    block_shards: (usize, usize),
    seat: Arc<Seat>,
    stream: Stream,
    /// Every card's: what it has done, by the names below.
    ends: Vec<[Arc<Event>; 3]>,
}

/// The steps before the moves, the copies to RAM, and those back.
const STEPS: usize = 0;
const OUT: usize = 1;
const BACK: usize = 2;

/// Whether `plan` asks for the RAM tier and this engine can serve it: no other node may read the
/// cards while blocks and snapshots move.
fn wanted(plan: &SM70ExecutionPlan) -> bool {
    plan.enable_prefix_cache
        && plan.hicache_cpu_gb > 0.0
        && !plan.scheduler.pd_role.is_disaggregated()
}

/// Fails when the machine does not have the RAM: pinned memory cannot be swapped out, and the kernel
/// would end the server in the middle of an answer. Asked before anything is loaded, and once more when
/// the model has pinned what it needs itself.
pub(super) fn check_host_memory(plan: &SM70ExecutionPlan) -> Result<()> {
    if plan.hicache_cpu_gb <= 0.0 {
        return Ok(());
    }
    if !wanted(plan) {
        warn!(
            hicache_gb = plan.hicache_cpu_gb,
            "--hicache-gb has no effect here: it needs the prefix cache and one node for all work"
        );
        return Ok(());
    }
    check_room(plan, host_memory())
}

/// The machine's CPU RAM, and how much of it is available.
fn host_memory() -> Option<(usize, usize)> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let bytes = |name| meminfo_bytes(&meminfo, name);
    Some((bytes("MemTotal:")?, bytes("MemAvailable:")?))
}

fn check_room(plan: &SM70ExecutionPlan, memory: Option<(usize, usize)>) -> Result<()> {
    let Some((total, available)) = memory else {
        return Ok(());
    };
    let asked = hicache_per_rank_bytes(plan.hicache_cpu_gb, 1);
    fits_in(
        asked,
        available,
        SPARE_HOST_BYTES.min(total / SPARE_HOST_SHARE),
    )
}

fn meminfo_bytes(meminfo: &str, name: &str) -> Option<usize> {
    let line = meminfo.lines().find(|l| l.starts_with(name))?;
    let kib: usize = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib << 10)
}

fn fits_in(asked: usize, available: usize, spare: usize) -> Result<()> {
    if asked.saturating_add(spare) > available {
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        bail!(
            "--hicache-gb {:.1} does not fit: {:.1} GiB of CPU RAM is available, and {:.0} GiB of \
             that stays free",
            gib(asked),
            gib(available),
            gib(spare)
        );
    }
    Ok(())
}

impl StageHostTier {
    /// All cards of the stage call this together, when the model is loaded.
    pub(super) fn alloc(
        sess: &Session,
        seat: &Arc<Seat>,
        plan: &SM70ExecutionPlan,
        runner: &PpStageRunner,
    ) -> Result<Option<Self>> {
        if !wanted(plan) {
            return Ok(None);
        }
        let Some(view) = runner.host_tier_view() else {
            return Ok(None);
        };
        let cards = seat.cards();
        let size = HostTierSize::split(
            hicache_per_rank_bytes(plan.hicache_cpu_gb, cards),
            ram_per_card(&view.blocks, cards),
            ram_per_card(&view.snapshots, cards),
        );
        let size = seat.meet(size)?.into_iter().fold(size, HostTierSize::min);
        if size.is_empty() {
            return Ok(None);
        }
        // Nobody pins anything between the first card's look at the RAM and the last card's arrival.
        let memory = seat.meet(host_memory())?;
        check_room(plan, memory[0])?;
        let done = || -> Result<Arc<Event>> { Ok(Arc::new(Event::new(sess, false)?)) };
        let tier = Self {
            size,
            blocks: HostSlab::alloc(view.blocks, size.blocks, Some(seat))?,
            snapshots: HostSlab::alloc(view.snapshots, size.snapshots, Some(seat))?,
            block_shards: view.block_shards,
            seat: Arc::clone(seat),
            stream: Stream::new(sess, false)?,
            ends: seat.meet([done()?, done()?, done()?])?,
        };
        if seat.card() == 0 {
            info!(
                blocks = size.blocks,
                tokens = size.blocks * plan.block_size.max(1),
                snapshots = size.snapshots,
                gib = format_args!("{:.1}", (cards * size.bytes()) as f64 / (1u64 << 30) as f64),
                "CPU RAM pinned for context that leaves the cards"
            );
        }
        Ok(Some(tier))
    }

    pub(super) fn size(&self) -> HostTierSize {
        self.size
    }

    /// Queues `moves` between the work already on `compute` and whatever follows. A step needs all
    /// cards: if the one with a failed copy stayed out of it, the others would wait for its results
    /// forever. So a failure on any card is one on all of them, for good: what they hold can no longer
    /// be trusted.
    pub(super) fn run(
        &self,
        runner: &mut PpStageRunner,
        moves: &HostMoves,
        compute: OnecatStream,
    ) -> Result<()> {
        if moves.out.is_empty() && moves.back.is_empty() {
            return Ok(());
        }
        let out = RecordMoves::out(&moves.out, self.block_shards)?;
        let back = RecordMoves::back(&moves.back, self.block_shards)?;
        let agree = |done| {
            let done = self.seat.agree(done);
            done.context("context could not be copied to or from CPU RAM")
        };
        agree(self.begin(runner, &out, &back, compute))?;
        agree(self.save(&out))?;
        agree(self.load(&back))?;
        agree(self.wait_for_all(compute, BACK))
    }

    fn begin(
        &self,
        runner: &mut PpStageRunner,
        out: &RecordMoves,
        back: &RecordMoves,
        compute: OnecatStream,
    ) -> Result<()> {
        // Rows in RAM change where blocks come back, and in blocks that the pool has lent.
        let rows_change = !back.blocks.is_empty() || out.blocks.iter().any(|&(_, to)| is_lent(to));
        runner.note_host_moves(&out.snapshots, &back.snapshots, rows_change)?;
        self.has_done(STEPS, compute)
    }

    fn save(&self, out: &RecordMoves) -> Result<()> {
        let stream = self.stream.raw();
        self.wait_for_all(stream, STEPS)?;
        for run in join_neighbours(out.blocks.iter().copied()) {
            match lent(run) {
                Some(run) => self.blocks.save_to_blocks(run, stream)?,
                None => self.blocks.save(run, stream)?,
            }
        }
        for run in join_neighbours(out.snapshots.iter().copied()) {
            self.snapshots.save(run, stream)?;
        }
        self.has_done(OUT, stream)
    }

    fn load(&self, back: &RecordMoves) -> Result<()> {
        let stream = self.stream.raw();
        self.wait_for_all(stream, OUT)?;
        for run in join_neighbours(back.blocks.iter().copied()) {
            match lent(run) {
                Some(run) => self.blocks.load_from_blocks(run, stream)?,
                None => self.blocks.load(run, stream)?,
            }
        }
        for run in join_neighbours(back.snapshots.iter().copied()) {
            self.snapshots.load(run, stream)?;
        }
        self.has_done(BACK, stream)
    }

    /// This card has done `which` when it is through with what is queued on `stream`.
    fn has_done(&self, which: usize, stream: OnecatStream) -> Result<()> {
        ops_mem::event_record(&self.ends[self.seat.card()][which], stream)
    }

    /// Whatever is queued on `stream` from now on starts when every card has done `which`.
    fn wait_for_all(&self, stream: OnecatStream, which: usize) -> Result<()> {
        for card in &self.ends {
            ops_mem::stream_wait_event(stream, &card[which])?;
        }
        Ok(())
    }
}

impl Drop for StageHostTier {
    fn drop(&mut self) {
        // The pinned memory must outlive the copies.
        let _ = self.stream.sync();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: usize = HICACHE_SKIP_KV_EVICT_L1_BLOCK;

    fn block_out(block: usize, host: usize) -> HiCacheEvictOp {
        HiCacheEvictOp {
            block_hash: 1,
            l1_block_id: block,
            l2_slot_id: host,
            gdn_snapshot_slot: None,
            host_snapshot_slot: None,
        }
    }

    fn snapshot_back(host: usize, slot: usize) -> HiCachePrefetchOp {
        HiCachePrefetchOp {
            block_hash: 1,
            l2_slot_id: NONE,
            dst_l1_block_id: NONE,
            dst_gdn_snapshot_slot: Some(slot),
            host_snapshot_slot: Some(host),
        }
    }

    #[test]
    fn blocks_and_snapshots_are_told_apart() {
        let snapshot_out = HiCacheEvictOp {
            gdn_snapshot_slot: Some(6),
            host_snapshot_slot: Some(2),
            ..block_out(NONE, NONE)
        };
        let out = RecordMoves::out(&[block_out(5, 0), snapshot_out, block_out(6, 1)], (1, 0));
        let out = out.unwrap();
        assert_eq!(out.blocks, [(5, 0), (6, 1)]);
        assert_eq!(out.snapshots, [(6, 2)]);

        let block_back = HiCachePrefetchOp {
            block_hash: 1,
            l2_slot_id: 3,
            dst_l1_block_id: 9,
            dst_gdn_snapshot_slot: None,
            host_snapshot_slot: None,
        };
        let back = RecordMoves::back(&[block_back, snapshot_back(2, 7)], (1, 0)).unwrap();
        assert_eq!(back.blocks, [(9, 3)]);
        assert_eq!(back.snapshots, [(7, 2)]);

        let mixed = HiCachePrefetchOp {
            dst_gdn_snapshot_slot: Some(1),
            ..block_back
        };
        assert!(RecordMoves::back(&[mixed], (1, 0)).is_err());
    }

    #[test]
    fn moves_reach_the_next_stage_unchanged() {
        let restored = HiCachePrefetchOp {
            block_hash: 0,
            l2_slot_id: 3,
            dst_l1_block_id: 9,
            dst_gdn_snapshot_slot: None,
            host_snapshot_slot: None,
        };
        let moves = HostMoves {
            out: vec![
                HiCacheEvictOp {
                    block_hash: 0,
                    ..block_out(70_000, 5)
                },
                HiCacheEvictOp {
                    block_hash: 0,
                    gdn_snapshot_slot: Some(6),
                    host_snapshot_slot: Some(2),
                    ..block_out(NONE, NONE)
                },
            ],
            back: vec![
                restored,
                HiCachePrefetchOp {
                    block_hash: 0,
                    ..snapshot_back(1, 7)
                },
            ],
        };
        let sent = moves.encode();
        let got = HostMoves::decode(&sent).unwrap();
        assert_eq!((got.out, got.back), (moves.out, moves.back));
        assert!(HostMoves::decode(&sent[..sent.len() - 1]).is_err());
        assert!(HostMoves::decode(&[9, 0, 0, 0]).is_err());
    }

    #[test]
    fn lent_blocks_are_told_apart_from_places_in_ram() {
        let places = [0, 1, LENT_BLOCKS + 900, LENT_BLOCKS + 901, 2];
        let ops = places
            .iter()
            .zip(40..)
            .map(|(&to, from)| block_out(from, to));
        let moves = HostMoves {
            out: ops.collect(),
            back: Vec::new(),
        };
        let got = HostMoves::decode(&moves.encode()).unwrap();
        let out = RecordMoves::out(&got.out, (1, 0)).unwrap();
        // Their order counts: what a lent block held may have to move on first.
        let runs: Vec<_> = join_neighbours(out.blocks).into_iter().collect();
        let lent: Vec<_> = runs.iter().map(|&run| lent(run)).collect();
        let run = |card, host, count| RecordRun { card, host, count };
        assert_eq!(lent, [None, Some(run(42, 900, 2)), None]);
        assert_eq!((runs[0], runs[2]), (run(40, 0, 2), run(44, 2, 1)));
    }

    #[test]
    fn cards_that_share_the_blocks_each_move_their_own() {
        let ops: Vec<_> = (0..6).map(|i| block_out(10 + i, i)).collect();
        let first = RecordMoves::out(&ops, (2, 0)).unwrap();
        let second = RecordMoves::out(&ops, (2, 1)).unwrap();
        assert_eq!(first.blocks, [(5, 0), (6, 2), (7, 4)]);
        assert_eq!(second.blocks, [(5, 1), (6, 3), (7, 5)]);
        let none = RecordMoves::out(&ops[..1], (2, 1)).unwrap();
        assert_eq!(none, RecordMoves::default());
    }

    #[test]
    fn the_machine_keeps_some_ram() {
        let meminfo = "MemTotal:  131000000 kB\nMemAvailable:   62914560 kB\n";
        let available = meminfo_bytes(meminfo, "MemAvailable:").unwrap();
        assert_eq!(available, 60 << 30);
        assert!(fits_in(48 << 30, available, SPARE_HOST_BYTES).is_ok());
        let e = fits_in(49 << 30, available, SPARE_HOST_BYTES).unwrap_err();
        let e = e.to_string();
        assert!(e.contains("--hicache-gb 49.0 does not fit"), "{e}");
        assert_eq!(meminfo_bytes("MemTotal: 1 kB", "MemAvailable:"), None);
    }
}
