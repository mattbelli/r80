// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Stage 0 Pipeline-Parallel Coordinator Client & Cluster Handshake.

use std::collections::VecDeque;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use r80_kv::HostTierSize;
use r80_ops::ONECAT_NCCL_ID_BYTES;
use r80_ops::comm as ops_comm;
use r80_plan::{
    EngineConfig, ModelConfig, SM70ExecutionPlan, STAGING_BLOCKS_PER_SLOT, staging_slots,
};
use tracing::{info, warn};

use crate::engine::StartupBreakdown;

use super::adaptive_verify::SpecSlotState;
use super::ahead::RoundAhead;
use super::block_table_sync::SlotBlockTableSync;
use super::draft_cut::{Company, DraftCut};
use super::host_tier::HostMoves;
use super::ib_ring::StageLink;
use super::pd_ctrl::PdClusterTransport;
use super::radix_sync::DistributedRadixTracker;
use super::round_clock::RoundClock;
use super::round_log;
use super::stage_address::{StageListener, has_own_link, send_at_once};
use super::stage_worker::LocalPpStagePool;
use super::tcp_link::accept_link;
use super::wire::{
    PpStepWire, PpWireFrame, PrefixControlDelta, StageReadyReport, StageStepReply,
    TAG_CLUSTER_READY, TAG_HELLO, TAG_HOST_MOVES, TAG_NCCL_INIT, TAG_SHUTDOWN, TAG_STAGE_READY,
    TAG_STEP, TAG_TOKENS, WireReader, WireWriter, read_frame, write_frame,
};

#[derive(Debug, Clone)]
pub(super) struct InFlightSeq {
    pub(super) slot: i32,
    pub(super) pos: i32,
    pub(super) tok: i32,
}

#[derive(Debug, Clone)]
pub(super) struct InFlightMb {
    pub(super) micro_batch_id: u32,
    pub(super) verify_k: usize,
    pub(super) seqs: Vec<InFlightSeq>,
    pub(super) company: Company,
}

pub(crate) struct PpClusterGeometry {
    pub(crate) usable_kv_blocks: usize,
    /// The first ones of these have their rows on the cards of every stage.
    pub(crate) kv_blocks_on_card: usize,
    pub(crate) usable_gdn_slots: usize,
    pub(crate) num_prefix_slots: usize,
    pub(crate) captured_buckets: Vec<usize>,
    pub(crate) graph_max_kv_len: i32,
    pub(crate) has_vision_tower: bool,
    /// The cards can keep a restart point behind words of earlier steps.
    pub(crate) keeps_points: bool,
    pub(crate) pd_transport: Option<Arc<PdClusterTransport>>,
    pub(crate) host_tier: HostTierSize,
}

pub(crate) struct PpCoordinator {
    pub(super) stage0_pool: LocalPpStagePool,
    pub(super) peer_streams: Vec<TcpStream>, // ordered [stage 1, stage 2, ..., stage pp_size - 1]
    pub(super) local_pending_mb_ids: VecDeque<u32>,
    pub(super) pp_size: usize,
    pub(super) dcp_size: usize,
    pub(super) vocab_size: usize,
    pub(super) block_size: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) captured_verify_shapes: Vec<(usize, usize)>,
    pub(super) dspark_enabled: bool,
    /// Words the drafter makes per round.
    pub(super) draft_width: usize,
    /// Words that end an answer: no round is started ahead behind one.
    pub(super) end_tokens: Vec<i32>,
    pub(super) spec_dynamic: bool,
    pub(super) draft_cut: DraftCut,
    /// Drafts may be copied from a sequence's text. Off with `ONECAT_COPY_DRAFTS=0`.
    pub(super) copies: bool,
    pub(super) staging_base: i32,
    pub(super) staging_per_slot: usize,
    pub(super) spec_slots: Vec<SpecSlotState>,
    pub(super) in_flight: VecDeque<InFlightMb>,
    /// Rounds may be sent ahead of the answer to the one before. On with `ONECAT_WORK_AHEAD=1`.
    pub(super) works_ahead: bool,
    /// The round that was sent ahead behind the one whose answer comes next.
    pub(super) ahead: Option<RoundAhead>,
    /// So many rounds were sent ahead, and so many of them were run.
    pub(super) sent_ahead: u64,
    pub(super) ran_ahead: u64,
    pub(super) in_flight_prefill_replies: usize,
    pub(super) in_flight_prefill_slots: Vec<i32>,
    pub(super) pending_commit_slots: Vec<i32>,
    pub(super) pending_commit_accept_idx: Vec<i32>,
    pub(super) pending_kv_copy_src: Vec<i32>,
    pub(super) pending_kv_copy_dst: Vec<i32>,
    pub(super) radix_tracker: DistributedRadixTracker,
    pub(super) pending_prefix_deltas: Vec<PrefixControlDelta>,
    pub(super) bt_tx_sync: SlotBlockTableSync,
    pub(super) dspark_rounds: u64,
    pub(super) dspark_accepted_tokens: u64,
    /// Words that rounds checked, the anchors included.
    pub(super) dspark_checked_rows: u64,
    /// Accepted words that were copied from the text.
    pub(super) dspark_copied_tokens: u64,
    pub(super) clock: RoundClock,
    shutdown_sent: bool,
}

impl PpCoordinator {
    pub(crate) fn start(
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
    ) -> Result<(Self, StartupBreakdown, PpClusterGeometry)> {
        let t_total = Instant::now();
        let t_boot = Instant::now();
        let pp_size = config.pp_size;
        if pp_size == 0 || config.pp_stage != 0 {
            bail!(
                "PpCoordinator requires pp_size >= 1 and pp_stage == 0 (got {}/{})",
                config.pp_stage,
                pp_size
            );
        }

        let pd_listener = if plan.scheduler.pd_role.is_disaggregated() {
            Some(PdClusterTransport::bind_listener(
                config.pp_master.as_deref(),
            )?)
        } else {
            None
        };

        let (link, mut peer_streams) = if pp_size > 1 {
            let own_link = has_own_link(config.pp_master.as_deref());
            ensure!(
                !own_link || pp_size == 2,
                "a link without NCCL joins two stages, not {pp_size}"
            );
            let listener = StageListener::bind(config.pp_master.as_deref())?;
            info!(
                master = config.pp_master.as_deref().unwrap_or("default port"),
                pp_size,
                tp_size = config.tp_size,
                "PP Stage 0 listening for downstream stages 1..{}",
                pp_size - 1
            );

            let num_links = if own_link { 0 } else { pp_size - 1 };
            let mut link_uids = Vec::with_capacity(num_links);
            let mut link_uids_wire = Vec::with_capacity(num_links * ONECAT_NCCL_ID_BYTES);
            for _ in 0..num_links {
                let uid = ops_comm::get_nccl_unique_id()?;
                link_uids_wire.extend_from_slice(&uid);
                link_uids.push(uid);
            }

            let mut peers: Vec<Option<TcpStream>> = (0..pp_size).map(|_| None).collect();
            let mut connected = 0usize;
            while connected < pp_size - 1 {
                let (mut sock, addr) = listener.accept()?;
                send_at_once(&sock);
                let _ = sock.set_read_timeout(Some(Duration::from_secs(600)));
                let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
                let (tag, payload) = read_frame(&mut sock)?;
                if tag != TAG_HELLO {
                    bail!("unexpected handshake tag {tag} from {addr}");
                }
                let mut r = WireReader::new(&payload);
                let peer_stage = r.u32()? as usize;
                let peer_tp = r.u32()? as usize;
                let peer_pp = r.u32()? as usize;
                if peer_stage == 0 || peer_stage >= pp_size || peer_pp != pp_size {
                    bail!(
                        "invalid PP peer hello from {addr}: stage={peer_stage} pp={peer_pp} (expected 1..{} / {})",
                        pp_size - 1,
                        pp_size
                    );
                }
                // Stages agree on blocks and slots, not on cards, unless they split the context.
                if peer_tp != config.tp_size && plan.dcp_size > 1 {
                    bail!(
                        "TP mismatch from stage {peer_stage}: got tp={peer_tp}, expected {}",
                        config.tp_size
                    );
                }
                if peers[peer_stage].is_some() {
                    bail!("duplicate connection for PP stage {peer_stage} from {addr}");
                }
                info!(peer_stage, %addr, "PP stage connected");
                peers[peer_stage] = Some(sock);
                connected += 1;
            }

            let mut peer_streams = Vec::with_capacity(pp_size.saturating_sub(1));
            for (s, peer) in peers.iter_mut().enumerate().take(pp_size).skip(1) {
                let sock = peer
                    .take()
                    .ok_or_else(|| anyhow::anyhow!("missing TCP connection for PP stage {s}"))?;
                peer_streams.push(sock);
            }

            let link = if own_link {
                StageLink::Tcp(accept_link(&listener, &mut peer_streams[0])?)
            } else {
                // Broadcast the per-link 2-rank IB NCCL unique IDs (`pp_size - 1` links) immediately.
                for sock in &mut peer_streams {
                    write_frame(sock, TAG_NCCL_INIT, &link_uids_wire)?;
                }
                StageLink::Nccl(link_uids)
            };
            (link, peer_streams)
        } else {
            info!(
                tp_size = config.tp_size,
                mtp_steps = config.mtp_steps,
                "single-node PP=1 coordinator starting (local DSpark5 speculative engine)"
            );
            (StageLink::Nccl(Vec::new()), Vec::new())
        };

        // Start Stage 0's local TP4 pool (runs per-link IB NCCL init + .1cw load + CUDA Graph
        // capture in parallel with Stages 1..PP-1!).
        let stage0_pool = LocalPpStagePool::start(config, model_cfg, plan, link, t_boot)?;

        // Collect StageReadyReport from Stages 1..PP-1.
        let mut all_reports = vec![stage0_pool.report.clone()];
        for (idx, sock) in peer_streams.iter_mut().enumerate() {
            let stage_id = idx + 1;
            let (tag, payload) = read_frame(sock).with_context(|| {
                format!("failed reading TAG_STAGE_READY from PP stage {stage_id}")
            })?;
            if tag != TAG_STAGE_READY {
                bail!("expected TAG_STAGE_READY from stage {stage_id}, got tag {tag}");
            }
            let rep = StageReadyReport::decode(&payload)?;
            info!(
                stage = stage_id,
                usable_kv_blocks = rep.usable_kv_blocks,
                on_card = rep.kv_blocks_on_card,
                pread_h2d_s = format!("{:.3}", rep.pread_h2d_s),
                graph_s = format!("{:.3}", rep.graph_s),
                buckets = ?rep.captured_buckets,
                "PP stage ready"
            );
            all_reports.push(rep);
        }

        let raw_usable_kv_blocks = all_reports
            .iter()
            .map(|r| r.usable_kv_blocks)
            .min()
            .unwrap_or(16);
        let usable_gdn_slots = all_reports
            .iter()
            .map(|r| r.usable_gdn_slots)
            .min()
            .unwrap_or(plan.max_concurrency);
        let num_prefix_slots = all_reports
            .iter()
            .map(|r| r.num_prefix_slots)
            .min()
            .unwrap_or(0);
        let graph_max_kv_len = all_reports
            .iter()
            .map(|r| r.graph_max_kv_len)
            .min()
            .unwrap_or(16384);

        // Intersect captured CUDA Graph buckets & verify shapes across all stages so every node agrees!
        let mut captured_buckets = all_reports[0].captured_buckets.clone();
        for rep in &all_reports[1..] {
            captured_buckets.retain(|b| rep.captured_buckets.contains(b));
        }
        let mut captured_verify_shapes = all_reports[0].captured_verify_shapes.clone();
        for rep in &all_reports[1..] {
            captured_verify_shapes.retain(|s| rep.captured_verify_shapes.contains(s));
        }

        let dcp_size = plan.dcp_size.max(1);
        let draft_width = all_reports.last().map_or(0, |r| r.draft_width);
        let dspark_enabled = config.mtp_steps > 0 && draft_width > 0;
        let num_spec_slots = staging_slots(usable_gdn_slots, plan.max_concurrency);
        let (staging_per_slot, staging_reserve) = if dspark_enabled {
            let ideal = num_spec_slots * STAGING_BLOCKS_PER_SLOT;
            let fallback = num_spec_slots * dcp_size.max(2);
            if raw_usable_kv_blocks > ideal + 16 {
                (STAGING_BLOCKS_PER_SLOT, ideal)
            } else if raw_usable_kv_blocks > fallback + 16 {
                (dcp_size.max(2), fallback)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        let usable_kv_blocks =
            (raw_usable_kv_blocks.saturating_sub(staging_reserve) / dcp_size) * dcp_size;
        let staging_base = usable_kv_blocks as i32;
        let dspark_enabled = dspark_enabled && staging_per_slot >= 2;

        let spec_dynamic = config.spec_dynamic && dspark_enabled;
        if dspark_enabled {
            info!(
                pp_size,
                spec_dynamic,
                verify_shapes = ?captured_verify_shapes,
                usable_kv_blocks,
                staging_base,
                staging_per_slot,
                staging_reserve,
                "DSpark5 PP speculative verification ENABLED"
            );
        }

        // Send final cluster handshake to Stages 1..PP-1.
        let mut ready_w = WireWriter::with_capacity(64);
        ready_w.u64(usable_kv_blocks as u64);
        ready_w.u32(captured_buckets.len() as u32);
        for &b in &captured_buckets {
            ready_w.u32(b as u32);
        }
        for sock in &mut peer_streams {
            write_frame(sock, TAG_CLUSTER_READY, &ready_w.buf)?;
            let _ = sock.set_read_timeout(Some(Duration::from_secs(300)));
            let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
        }

        let pd_transport = if let Some(pd_lis) = pd_listener {
            let stage0_xfer = stage0_pool.pd_xfer_pool().ok_or_else(|| {
                anyhow::anyhow!(
                    "Stage 0 missing PdStageXferPool in {:?} mode",
                    plan.scheduler.pd_role
                )
            })?;
            Some(PdClusterTransport::accept_stages(
                pd_lis,
                stage0_xfer,
                pp_size,
                config.tp_size,
                dcp_size,
                plan.block_size.max(1),
                dspark_enabled,
            )?)
        } else {
            None
        };

        let boot_s = all_reports.iter().map(|r| r.boot_s).fold(0.0_f64, f64::max);
        let pread_h2d_s = all_reports
            .iter()
            .map(|r| r.pread_h2d_s)
            .fold(0.0_f64, f64::max);
        let broadcast_s = all_reports
            .iter()
            .map(|r| r.broadcast_s)
            .fold(0.0_f64, f64::max);
        let repack_s = all_reports
            .iter()
            .map(|r| r.repack_s)
            .fold(0.0_f64, f64::max);
        let graph_s = all_reports
            .iter()
            .map(|r| r.graph_s)
            .fold(0.0_f64, f64::max);
        let total_file_bytes: u64 = all_reports.iter().map(|r| r.total_file_bytes).sum();
        let aggregate_gb_per_s = if pread_h2d_s > 0.0 {
            (total_file_bytes as f64) / 1e9 / pread_h2d_s
        } else {
            0.0
        };
        let total_ready_s = t_total.elapsed().as_secs_f64();

        let mut mtp_captured_buckets = if dspark_enabled {
            captured_verify_shapes
                .iter()
                .map(|&(vb, vk)| vb * vk)
                .collect::<Vec<usize>>()
        } else {
            Vec::new()
        };
        mtp_captured_buckets.sort_unstable();
        mtp_captured_buckets.dedup();

        let startup = StartupBreakdown {
            boot_s,
            pread_h2d_s,
            broadcast_s,
            repack_s,
            graph_s,
            total_ready_s,
            total_file_bytes,
            aggregate_gb_per_s,
            captured_buckets: captured_buckets.clone(),
            mtp_steps: if dspark_enabled { draft_width } else { 0 },
            mtp_captured_buckets,
            kv_resident: Default::default(),
            lm_head_policy: plan.accel.lm_head.policy.as_str().to_string(),
            lm_head_reason: plan.accel.lm_head.reason.clone(),
        };

        let stage0_has_vision_tower = stage0_pool.has_vision_tower;
        let keeps_points = stage0_pool.keeps_points
            && std::env::var("ONECAT_KEEP_ANSWERS").map_or(true, |on| on != "0");
        let works_ahead = pp_size > 1
            && stage0_pool.keeps_only_rows
            && std::env::var("ONECAT_WORK_AHEAD").is_ok_and(|on| on == "1");
        let host_tier = all_reports
            .iter()
            .map(|r| r.host_tier)
            .reduce(HostTierSize::min)
            .unwrap_or_default();
        let on_card = all_reports.iter().map(|r| r.kv_blocks_on_card).min();
        let kv_blocks_on_card = on_card.unwrap_or(usable_kv_blocks);
        if host_tier.is_empty() && all_reports.iter().any(|r| !r.host_tier.is_empty()) {
            warn!("no CPU RAM tier: every stage needs --hicache-gb");
        }
        Ok((
            Self {
                stage0_pool,
                peer_streams,
                local_pending_mb_ids: VecDeque::new(),
                pp_size,
                dcp_size,
                vocab_size: model_cfg.vocab_size,
                block_size: plan.block_size.max(1),
                graph_max_kv_len,
                captured_buckets: captured_buckets.clone(),
                captured_verify_shapes,
                dspark_enabled,
                draft_width,
                end_tokens: [
                    model_cfg.eos_token_ids.as_slice(),
                    model_cfg.family.extra_eos_token_ids(),
                ]
                .concat(),
                spec_dynamic,
                draft_cut: DraftCut::default(),
                copies: spec_dynamic
                    && std::env::var("ONECAT_COPY_DRAFTS").map_or(true, |on| on != "0"),
                staging_base,
                staging_per_slot,
                spec_slots: vec![SpecSlotState::default(); num_spec_slots],
                in_flight: VecDeque::new(),
                works_ahead,
                ahead: None,
                sent_ahead: 0,
                ran_ahead: 0,
                in_flight_prefill_replies: 0,
                in_flight_prefill_slots: Vec::new(),
                pending_commit_slots: Vec::new(),
                pending_commit_accept_idx: Vec::new(),
                pending_kv_copy_src: Vec::new(),
                pending_kv_copy_dst: Vec::new(),
                radix_tracker: DistributedRadixTracker::new(plan.block_size.max(1)),
                pending_prefix_deltas: Vec::new(),
                bt_tx_sync: SlotBlockTableSync::default(),
                dspark_rounds: 0,
                dspark_accepted_tokens: 0,
                dspark_checked_rows: 0,
                dspark_copied_tokens: 0,
                clock: RoundClock::default(),
                shutdown_sent: false,
            },
            startup,
            PpClusterGeometry {
                usable_kv_blocks,
                kv_blocks_on_card,
                usable_gdn_slots,
                num_prefix_slots,
                captured_buckets,
                graph_max_kv_len,
                has_vision_tower: stage0_has_vision_tower,
                keeps_points,
                pd_transport,
                host_tier,
            },
        ))
    }

    /// Copies context between the cards and CPU RAM ahead of the next step.
    pub(crate) fn move_host_tier(&mut self, moves: HostMoves) -> Result<()> {
        if moves.out.is_empty() && moves.back.is_empty() {
            return Ok(());
        }
        self.draft_cut.interrupted();
        if !self.peer_streams.is_empty() {
            let frame = moves.encode();
            for sock in &mut self.peer_streams {
                write_frame(sock, TAG_HOST_MOVES, &frame)?;
            }
        }
        self.stage0_pool.move_host_tier(moves)
    }

    #[inline]
    pub(crate) fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Reads the pending DSpark-5 initial draft tokens generated for `slot` at the end of prefill
    /// (used by disaggregated Prefill clusters to ship initial drafts alongside the first token).
    pub(crate) fn slot_pending_drafts(&self, slot: i32) -> Option<[i32; 5]> {
        let state = self.spec_slots.get(usize::try_from(slot).ok()?)?;
        let (_, _, drafts) = state.pending_drafts.as_ref()?;
        drafts.words.as_slice().try_into().ok()
    }

    /// Injects DSpark-5 initial drafts received from a remote Prefill cluster into Decode `slot`
    /// so Decode immediately enters Step-1 6-token CUDA-Graph verify with zero warmup step.
    pub(crate) fn inject_pd_initial_drafts(
        &mut self,
        slot: i32,
        pos: i32,
        first_token: i32,
        drafts: [i32; 5],
    ) {
        if !self.dspark_enabled || slot < 0 || (slot as usize) >= self.spec_slots.len() {
            return;
        }
        self.bt_tx_sync.release_slot(slot);
        let st = &mut self.spec_slots[slot as usize];
        st.clear();
        st.pending_drafts = Some((pos, first_token, drafts.to_vec().into()));
    }

    pub(super) fn record_radix_step(&mut self, step: &PpStepWire) {
        let deltas = self.radix_tracker.observe_step(step);
        if !deltas.is_empty() {
            self.pending_prefix_deltas.extend(deltas);
        }
    }

    /// Queues `ReleaseSeq` + `ReleaseSlot` deltas for a finished/cancelled/preempted PP slot,
    /// draining any in-flight micro-batch referencing `slot` and clearing its speculative state
    /// so `StageRadixReplica` and Stage-3 `SlotPenaltyHistory` stay strictly isolated.
    pub fn release_finished_slot(&mut self, slot: i32) {
        let _ = self.drain_in_flight_prefill();
        if self
            .in_flight
            .iter()
            .any(|mb| mb.seqs.iter().any(|s| s.slot == slot))
        {
            let _ = self.drain_in_flight();
        }
        if slot >= 0 && (slot as usize) < self.spec_slots.len() {
            self.spec_slots[slot as usize].clear();
        }
        self.bt_tx_sync.release_slot(slot);
        if let Some(delta) = self.radix_tracker.release_slot(slot) {
            self.pending_prefix_deltas.push(delta);
        }
        if slot >= 0
            && !self
                .pending_prefix_deltas
                .contains(&PrefixControlDelta::ReleaseSlot { slot })
        {
            self.pending_prefix_deltas
                .push(PrefixControlDelta::ReleaseSlot { slot });
        }
    }

    /// Serializes `frame` for downstream PP stages `1..P-1` using lockstep per-slot `block_table`
    /// delta compression (cutting 256K `C=32` TCP frames from 524 KB to ~120 bytes).
    pub(super) fn encode_frame_for_peers(&mut self, frame: &PpWireFrame) -> Vec<u8> {
        round_log::sent(frame, self.block_size);
        let bt_deltas = self
            .bt_tx_sync
            .encode_deltas(&frame.step.input, self.block_size);
        frame.encode_with_bt_deltas(bt_deltas.as_deref())
    }

    pub(super) fn take_prefix_deltas(&mut self) -> Vec<PrefixControlDelta> {
        std::mem::take(&mut self.pending_prefix_deltas)
    }

    pub(super) fn take_maintenance(&mut self) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
        (
            std::mem::take(&mut self.pending_commit_slots),
            std::mem::take(&mut self.pending_commit_accept_idx),
            std::mem::take(&mut self.pending_kv_copy_src),
            std::mem::take(&mut self.pending_kv_copy_dst),
        )
    }

    pub(super) fn dispatch_frame(&mut self, frame: Arc<PpWireFrame>) -> Result<StageStepReply> {
        if self.pp_size <= 1 {
            return self.stage0_pool.execute_local_step(frame);
        }
        let payload = self.encode_frame_for_peers(&frame);
        for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
            write_frame(sock, TAG_STEP, &payload)
                .with_context(|| format!("failed sending TAG_STEP to PP stage {}", idx + 1))?;
        }
        let _ = self.stage0_pool.execute_local_step(frame)?;
        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        let (tag, reply) =
            read_frame(last_sock).context("failed reading TAG_TOKENS from final PP stage")?;
        if tag != TAG_TOKENS {
            bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
        }
        StageStepReply::decode(&reply)
    }

    pub(crate) fn shutdown(&mut self) {
        if self.shutdown_sent {
            return;
        }
        self.shutdown_sent = true;
        if !self.in_flight.is_empty() {
            let _ = self.drain_in_flight();
        }
        let _ = self.drain_in_flight_prefill();
        if self.dspark_rounds > 0 {
            let avg = self.dspark_accepted_tokens as f64 / self.dspark_rounds as f64;
            let checked = self.dspark_checked_rows as f64 / self.dspark_rounds as f64;
            info!(
                rounds = self.dspark_rounds,
                accepted_tokens = self.dspark_accepted_tokens,
                avg_accept_len = format!("{avg:.2}"),
                avg_checked_rows = format!("{checked:.2}"),
                copied_tokens = self.dspark_copied_tokens,
                sent_ahead = self.sent_ahead,
                ran_ahead = self.ran_ahead,
                times = self.draft_cut.times(),
                "DSpark5 PP speculative summary"
            );
        }
        for sock in &mut self.peer_streams {
            let _ = write_frame(sock, TAG_SHUTDOWN, &[]);
        }
        self.stage0_pool.shutdown();
    }
}

impl Drop for PpCoordinator {
    fn drop(&mut self) {
        self.shutdown();
    }
}
