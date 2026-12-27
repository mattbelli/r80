// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — A DFlash2 drafter whose context lives in one ring per state slot, beside the model's own.
//
// A model hands over its hidden state after some of its passes (`tap`) and has the drafter write the
// context rows of all tokens at the end of the step (`commit`), both captured with its forward pass.
// The drafter then drafts from the anchor, the last word that is certain: row 0 of its block is that
// word, the others are masks. A verify step writes the rows of refused drafts as well; the next block
// and the step after it overwrite them, so nothing has to be taken back.

use std::path::Path;
use std::sync::{Arc, Barrier};

use anyhow::{Context, Result, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::spec as ops_spec;
use r80_ops::tensor as ops_tensor;
use r80_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatSliceCopyDesc,
    OnecatSpecRingLayoutDesc, OnecatStream, PinnedBuf, Session,
};
use r80_plan::KvCodecKind;
use r80_weights::{LoadOptions, WORD_TABLE_FILE, WeightArena};
use tracing::info;

use crate::blocks::host_slab::RecordRow;
use crate::blocks::{
    BucketedGraphRunner, DraftHandoff, DraftTicket, DraftedWords, Draw, GPU_DRAWS_MAX, GpuDraws,
    GraphBucketPolicy, HostWordTable, PathDraws, StepDeviceStaging, UnifiedLmHead, VerifiedWords,
};

use super::{
    DFlash2DraftHeadMode, DFlash2HostConfig, SharedDFlash2Engine, detect_dflash2_meta,
    df_kv_bytes_per_block,
};

const KV_BLOCK: usize = 16;
/// Context tokens per pass through the drafter's input matrices.
const COMMIT_TOKENS: usize = 256;

/// The folder of a packed drafter, and how its weights get onto the cards.
pub struct DrafterSource<'a> {
    pub dir: &'a Path,
    pub comm: Option<&'a Comm>,
    pub loader_threads: usize,
}

/// What the drafter has to know about its model.
#[derive(Debug, Clone, Copy)]
pub struct RingDrafterConfig {
    pub rank: usize,
    pub tp_size: usize,
    /// Rows of the model's head, over all ranks and with those that only pad it.
    pub vocab_size: usize,
    /// Words the model knows. Each has a row in the word table.
    pub words: usize,
    pub hidden_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f64,
    pub max_context: usize,
    pub max_batch: usize,
    /// Tokens the model reads per step at most.
    pub max_step_tokens: usize,
    /// Words that a verify step checks at most, per sequence and in all.
    pub verify_rows: usize,
    pub verify_tokens: usize,
    /// The state slot that padded rows of a captured step write to.
    pub dummy_slot: i32,
    /// Words at a temperature are drafted from `score * sharpness / temperature`.
    pub sharpness: f32,
}

/// What a draft pass borrows from its model.
#[derive(Clone, Copy)]
pub struct DraftTarget<'a> {
    pub sess: &'a Session,
    pub comm: Option<&'a Comm>,
    pub lm_head: &'a UnifiedLmHead,
    pub workspace: &'a DeviceBuffer,
}

/// A verify step whose words are on the card and that nobody has looked at yet.
#[derive(Clone, Copy)]
pub struct VerifiedStep<'a> {
    pub input: &'a StepDeviceStaging,
    pub words: &'a DeviceBuffer,
    pub sequences: usize,
    /// Rows per sequence.
    pub rows: usize,
}

/// The last word of a sequence that is certain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Anchor {
    pub word: i32,
    pub position: i32,
    pub slot: i32,
}

impl Anchor {
    pub fn list(words: &[i32], positions: &[i32], slots: &[i32]) -> Vec<Self> {
        let places = positions.iter().zip(slots);
        words
            .iter()
            .zip(places)
            .map(|(&word, (&position, &slot))| Self {
                word,
                position,
                slot,
            })
            .collect()
    }
}

/// Sizes of the rings and of the block table that shows a ring twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RingShape {
    blocks: usize,
    table_blocks: usize,
    /// Tokens the table can show at most, with the query rows.
    longest: usize,
}

impl RingShape {
    /// Every row of a block sees `window` positions, its own included, and the whole block. A verify
    /// step writes up to `checked` rows, and those of refused drafts may cost nothing of that window.
    fn new(window: usize, rows: usize, checked: usize) -> Self {
        let blocks = (window + rows.max(checked)).div_ceil(KV_BLOCK);
        let longest = 2 * blocks * KV_BLOCK - 1 + rows;
        Self {
            blocks,
            table_blocks: longest.div_ceil(KV_BLOCK),
            longest,
        }
    }

    fn tokens(&self) -> usize {
        self.blocks * KV_BLOCK
    }
}

/// Where `spec_greedy_pack_draft_meta` puts what a draft pass starts from, in values of 32 bits. It
/// writes the block's words and positions in front, which this drafter lays out itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MetaLayout {
    slots: usize,
    positions: usize,
    words: usize,
    len: usize,
}

impl MetaLayout {
    fn new(rows: usize, max_sequences: usize) -> Self {
        let slots = 2 * rows * max_sequences;
        Self {
            slots,
            positions: slots + max_sequences,
            words: slots + 2 * max_sequences,
            len: slots + 3 * max_sequences,
        }
    }

    /// `[slots][positions][words]` for `run` sequences. Those without an anchor go to `dummy_slot`.
    fn fill(&self, out: &mut [i32], anchors: &[Anchor], run: usize, dummy_slot: i32) {
        let n = self.positions - self.slots;
        for s in 0..run {
            let anchor = anchors.get(s).copied().unwrap_or(Anchor {
                word: 0,
                position: 1,
                slot: dummy_slot,
            });
            out[s] = anchor.slot;
            out[n + s] = anchor.position;
            out[2 * n + s] = anchor.word;
        }
    }
}

/// Everything a captured draft pass reads and writes.
struct DraftPass {
    engine: SharedDFlash2Engine,
    words: Arc<HostWordTable>,
    ring: RingShape,
    layout: MetaLayout,
    meta: DeviceBuffer,
    block_table: DeviceBuffer,
}

impl DraftPass {
    fn rows(&self) -> usize {
        self.engine.max_steps() + 1
    }

    fn meta(&self, at: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.meta, at * 4)
    }

    fn run(&self, on: &DraftTarget<'_>, sequences: usize, stream: OnecatStream) -> Result<()> {
        let e = &self.engine;
        let input = |slot: usize| {
            DeviceMutPtr::from_buf_offset(&e.d_df_meta_slab, slot * e.meta_slot_elems * 4)
                .as_typed_mut_ptr::<i32>()
        };
        let anchors = |at| DevicePtr::from(self.meta(at)).as_typed_ptr::<i32>();
        ops_spec::spec_ring_layout(
            &OnecatSpecRingLayoutDesc {
                state_slots: anchors(self.layout.slots),
                anchor_positions: anchors(self.layout.positions),
                anchor_words: anchors(self.layout.words),
                out_words: input(0),
                out_positions: input(1),
                out_kv_rows: input(2),
                out_seq_lens: input(3),
                out_query_starts: input(4),
                out_block_table: DeviceMutPtr::from_buf(&self.block_table).as_typed_mut_ptr(),
                num_seqs: sequences as i32,
                rows: self.rows() as i32,
                ring_blocks: self.ring.blocks as i32,
                block_size: KV_BLOCK as i32,
                table_blocks: self.ring.table_blocks as i32,
                mask_word: e.shared.mask_token_id,
            },
            stream,
        )?;
        e.forward_draft(
            on.sess,
            on.comm,
            self.words.device_ptr(),
            on.lm_head,
            &self.block_table,
            on.workspace,
            sequences,
            e.max_steps(),
            self.ring.longest as i32,
            self.ring.table_blocks as i32,
            stream,
        )
    }
}

pub struct RingDrafter {
    pass: DraftPass,
    graphs: BucketedGraphRunner,
    draws: GpuDraws,
    /// The tapped hidden states of a step side by side: `[tokens, taps * hidden]` FP16.
    taps: DeviceBuffer,
    /// The context row of every token of a step.
    rows: DeviceBuffer,
    /// How sure the drafter was of each word of the last pass: `[sequences, drafts]` FP32.
    certainty: DeviceBuffer,
    /// On rank 0 only.
    handoff: Option<DraftHandoff>,
    /// `[slots][positions][words]` of the anchors that the CPU chose.
    anchors: PinnedBuf<i32>,
    anchors_read: Event,
    anchors_under_way: bool,
    dummy_slot: i32,
    max_sequences: usize,
    slot_bytes: usize,
    _weights: WeightArena,
}

impl RingDrafter {
    /// Loads the drafter without context: `resize` gives it that.
    pub fn load(
        sess: &Session,
        from: &DrafterSource<'_>,
        cfg: &RingDrafterConfig,
        stream: OnecatStream,
    ) -> Result<Self> {
        let threads = from.loader_threads.max(2);
        let options = LoadOptions {
            loader_threads: threads,
            repack_qpn2: false,
            strict_plan: false,
            ..Default::default()
        };
        let weights =
            WeightArena::load_rank(sess, from.comm, from.dir, cfg.rank, cfg.tp_size, &options)
                .with_context(|| format!("the drafter in {}", from.dir.display()))?;
        let meta = detect_dflash2_meta(&weights, stream)?
            .with_context(|| format!("{} holds no DFlash2 drafter", from.dir.display()))?;
        ensure!(
            meta.sliding_window > 0,
            "a drafter without a window does not fit into rings"
        );
        let rows = meta.max_steps() + 1;
        let ring = RingShape::new(meta.sliding_window as usize, rows, cfg.verify_rows);
        let words = HostWordTable::open(
            &from.dir.join(WORD_TABLE_FILE),
            cfg.words,
            cfg.hidden_size,
            threads,
        )?;
        let max_sequences = cfg.max_batch.clamp(1, GPU_DRAWS_MAX);
        let codec = KvCodecKind::Fp16;
        let host = DFlash2HostConfig {
            hidden_size: cfg.hidden_size as i32,
            vocab_size: cfg.vocab_size as i32,
            rms_eps: cfg.rms_eps,
            gemma_rms_norm: false,
            rope_theta: cfg.rope_theta,
            tp_size: cfg.tp_size,
            rank: cfg.rank,
            kv_codec: codec,
            block_size: KV_BLOCK as i32,
            total_kv_blocks: 1,
            max_pos: cfg.max_context + 2 * rows,
            max_step_tokens: COMMIT_TOKENS,
            max_batch: cfg.max_batch,
            max_blocks_per_seq_cap: 1,
            dummy_kv_block: 0,
            dummy_gdn_slot: 0,
            phys_dummy_gdn_slot: 0,
            df_max_batch: max_sequences,
            df_steps: 0,
            target_layer_ids: None,
            mask_token_id: None,
            draft_head_mode: DFlash2DraftHeadMode::QpnOrCertify,
            selector_edge_scale: 1.0,
            df_swa_kv_blocks: None,
            df_swa_dummy_kv_block: None,
        };
        let mut engine = SharedDFlash2Engine::init(sess, &weights, &meta, host, stream)?;
        let layout = MetaLayout::new(rows, max_sequences);
        let meta_buf = sess.alloc_zeroed(layout.len * 4, stream)?;
        let draws = GpuDraws::new(sess, cfg.sharpness, cfg.tp_size, stream)?;
        let certainty = sess.alloc_zeroed(max_sequences * (rows - 1) * 4, stream)?;
        let selector = engine
            .candidate_selector
            .as_mut()
            .context("the drafter has no table of word pairs")?;
        selector.certainty = Some(DeviceMutPtr::from_buf(&certainty));
        if draws.supported() {
            selector.draws = Some(PathDraws {
                temperatures: draws.draft_temperatures(),
                seeds: draws.seeds(),
                anchor_positions: DevicePtr::from_buf_offset(&meta_buf, layout.positions * 4),
            });
        }
        let slot_bytes = ring.blocks
            * df_kv_bytes_per_block(
                meta.num_layers,
                meta.num_key_value_heads,
                meta.head_dim as usize,
                cfg.tp_size,
                KV_BLOCK,
                codec,
            );
        if cfg.rank == 0 {
            info!(
                dir = %from.dir.display(),
                drafts = rows - 1,
                window = meta.sliding_window,
                slot_mb = slot_bytes as f64 / 1e6,
                "drafter ready, its word table stays in CPU RAM"
            );
        }
        Ok(Self {
            graphs: BucketedGraphRunner::new(
                sess,
                0,
                GraphBucketPolicy {
                    eager_buckets: Vec::new(),
                    allow_lazy_capture: false,
                    max_bucket: max_sequences,
                },
            )?,
            draws,
            taps: sess.alloc_buffer(
                cfg.max_step_tokens * engine.target_layer_ids().len() * cfg.hidden_size * 2,
            )?,
            rows: sess.alloc_buffer(cfg.max_step_tokens * 4)?,
            certainty,
            handoff: (cfg.rank == 0)
                .then(|| DraftHandoff::new(sess, rows - 1, cfg.verify_tokens, max_sequences))
                .transpose()?,
            anchors: PinnedBuf::filled(3 * max_sequences, 0)?,
            anchors_read: Event::new(sess, false)?,
            anchors_under_way: false,
            dummy_slot: cfg.dummy_slot,
            max_sequences,
            slot_bytes,
            _weights: weights,
            pass: DraftPass {
                block_table: sess.alloc_zeroed(max_sequences * ring.table_blocks * 4, stream)?,
                engine,
                words,
                ring,
                layout,
                meta: meta_buf,
            },
        })
    }

    /// Words per block: the anchor and the drafts behind it.
    pub fn rows(&self) -> usize {
        self.pass.rows()
    }

    /// The last draft pass behind its last norm: `[sequences, rows, hidden]` FP16.
    #[cfg(test)]
    pub(crate) fn hidden(&self) -> &DeviceBuffer {
        &self.pass.engine.d_draft_hidden
    }

    /// What `tap` kept of the last step: `[tokens, passes, hidden]` FP16.
    #[cfg(test)]
    pub(crate) fn taps(&self) -> &DeviceBuffer {
        &self.taps
    }

    /// The passes of the model, counted from 0, after which the drafter reads its hidden state.
    pub fn target_layer_ids(&self) -> &[usize] {
        self.pass.engine.target_layer_ids()
    }

    /// Context of one state slot on this rank.
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Room for `slots` state slots, all empty. Captured passes point to the old room.
    pub fn resize(&mut self, sess: &Session, slots: usize, stream: OnecatStream) -> Result<()> {
        ensure!(
            self.graphs.captured_buckets().is_empty(),
            "the drafter's context cannot move once a pass is captured"
        );
        self.pass
            .engine
            .resize_context(sess, slots * self.pass.ring.blocks, stream)
    }

    /// Keeps the model's hidden state after `pass`, `[tokens, hidden]` FP16, if the drafter reads it. The rows are
    /// those of a step from its token `first` on.
    pub fn tap(
        &self,
        pass: usize,
        hidden: DevicePtr,
        first: usize,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ids = self.target_layer_ids();
        let width = self.pass.engine.shared.hidden_size;
        let at = first * ids.len() * width as usize * 2;
        for column in (0..ids.len()).filter(|&c| ids[c] == pass) {
            ops_tensor::tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: hidden.as_ptr(),
                    dst: DeviceMutPtr::from_buf_offset(&self.taps, at).as_mut_ptr(),
                    num_rows: tokens,
                    copy_cols: width,
                    src_stride: width,
                    src_col_off: 0,
                    dst_stride: ids.len() as i32 * width,
                    dst_col_off: column as i32 * width,
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Writes the context rows of the step in `input` from what `tap` kept.
    pub fn commit(
        &self,
        sess: &Session,
        input: &StepDeviceStaging,
        tokens: i32,
        workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let positions = DevicePtr::from_buf(&input.d_positions);
        ops_spec::spec_ring_rows(
            DevicePtr::from_buf(&input.d_token_to_seq),
            positions,
            DevicePtr::from_buf(&input.d_state_slots),
            DeviceMutPtr::from_buf(&self.rows),
            tokens,
            self.pass.ring.tokens() as i32,
            stream,
        )?;
        let engine = &self.pass.engine;
        engine.shared.populate_context_kv_joined(
            sess,
            &engine.ctx_scratch_ref(),
            DevicePtr::from_buf(&self.taps),
            tokens,
            positions,
            DevicePtr::from_buf(&self.rows),
            workspace,
            stream,
        )
    }

    /// Every cache as a row of state slots.
    pub fn slot_rows(&self) -> Vec<RecordRow> {
        let sh = &self.pass.engine.shared;
        let bytes = self.slot_bytes / (2 * sh.num_layers);
        let caches = sh.k_caches.iter().chain(&sh.v_caches);
        caches.map(|cache| RecordRow::new(cache, bytes)).collect()
    }

    /// Copies whole rings, from the first slot of each pair to the second.
    pub fn copy_slots(&self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        let sh = &self.pass.engine.shared;
        // FP16 rows without scales: a slot's share of each cache is in one piece.
        let bytes = self.slot_bytes / (2 * sh.num_layers);
        for &(from, to) in copies {
            let at = |slot: i32| {
                usize::try_from(slot)
                    .ok()
                    .map(|s| s * bytes)
                    .filter(|at| at + bytes <= sh.df_kv_bytes)
                    .with_context(|| format!("the drafter has no state slot {slot}"))
            };
            let (from, to) = (at(from)?, at(to)?);
            for cache in sh.k_caches.iter().chain(&sh.v_caches) {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(cache, to),
                    DevicePtr::from_buf_offset(cache, from),
                    bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Temperature and seed per sequence, 0 for the best path.
    pub fn set_draws(&mut self, draws: &[Draw], stream: OnecatStream) -> Result<()> {
        self.draws.set(draws, stream)
    }

    pub fn draws(&self) -> &GpuDraws {
        &self.draws
    }

    /// The verified words of the step at hand are ready behind what `stream` holds so far.
    pub fn record_verify_done(&self, stream: OnecatStream) -> Result<()> {
        let handoff = self.handoff.as_ref();
        handoff.map_or(Ok(()), |h| h.record_verify_done(stream))
    }

    /// Lets `stream` overwrite the verified words once the CPU has those of the last step.
    pub fn wait_verified_read(&self, stream: OnecatStream) -> Result<()> {
        let handoff = self.handoff.as_ref();
        handoff.map_or(Ok(()), |h| h.wait_verified_read(stream))
    }

    /// Captures the draft pass for each number of sequences in `buckets`, all ranks in step.
    pub fn capture(
        &mut self,
        on: &DraftTarget<'_>,
        rank: usize,
        buckets: &[usize],
        barrier: Option<&Barrier>,
        stream: OnecatStream,
    ) -> Result<Vec<usize>> {
        let (pass, anchors) = (&self.pass, &mut self.anchors);
        let (layout, dummy) = (pass.layout, self.dummy_slot);
        self.graphs.capture_buckets_lockstep(
            rank,
            "ring drafter",
            buckets,
            barrier,
            stream,
            |bucket, stream| {
                layout.fill(anchors, &[], bucket, dummy);
                ops_mem::memcpy_h2d_slice_async(pass.meta(layout.slots), anchors, stream)?;
                ops_mem::stream_sync(stream)
            },
            |bucket, stream| pass.run(on, bucket, stream),
        )
    }

    fn check(&self, sequences: usize) -> Result<()> {
        ensure!(
            sequences <= self.max_sequences,
            "drafts for {sequences} sequences at once, at most {}",
            self.max_sequences
        );
        Ok(())
    }

    /// Drafts for `sequences`, whose anchors are on the card. The ticket is rank 0's.
    fn launch(
        &mut self,
        on: &DraftTarget<'_>,
        sequences: usize,
        verified: Option<VerifiedWords<'_>>,
        stream: OnecatStream,
    ) -> Result<Option<DraftTicket>> {
        if let Some(handoff) = &self.handoff {
            handoff.wait_drafts_read(stream)?;
        }
        match self.graphs.select_bucket(sequences) {
            Some(bucket) => self.graphs.launch_bucket(bucket, stream)?,
            None => self.pass.run(on, sequences, stream)?,
        }
        let engine = &self.pass.engine;
        let shape = (sequences, engine.max_steps());
        let drafted = DraftedWords {
            words: &engine.d_draft_out_ids,
            certainty: Some(&self.certainty),
        };
        self.handoff
            .as_mut()
            .map(|h| h.enqueue(on.sess, &drafted, shape, verified, stream))
            .transpose()
    }

    /// Finds the first word of each sequence that a verify step changed and drafts behind it, all on
    /// the card.
    pub fn draft_after_verify(
        &mut self,
        on: &DraftTarget<'_>,
        step: &VerifiedStep<'_>,
        stream: OnecatStream,
    ) -> Result<Option<DraftTicket>> {
        if step.sequences == 0 {
            return Ok(None);
        }
        self.check(step.sequences)?;
        let bucket = self.graphs.select_bucket(step.sequences);
        ops_spec::spec_greedy_pack_draft_meta(
            &ops_spec::SpecGreedyPackDraftMetaArgs {
                verify_tokens: DevicePtr::from_buf(step.words),
                input_tokens: DevicePtr::from_buf(&step.input.d_token_ids),
                positions: DevicePtr::from_buf(&step.input.d_positions),
                state_slots: DevicePtr::from_buf(&step.input.d_state_slots),
                out_draft_meta: self.pass.meta(0),
                actual_b: step.sequences as i32,
                run_b: bucket.unwrap_or(step.sequences) as i32,
                verify_k: step.rows as i32,
                draft_block_size: self.rows() as i32,
                max_draft_batch: self.max_sequences as i32,
                dummy_state_slot: self.dummy_slot,
                noise_token_id: self.pass.engine.shared.mask_token_id,
            },
            stream,
        )?;
        let verified = VerifiedWords {
            words: step.words,
            count: step.sequences * step.rows,
        };
        self.launch(on, step.sequences, Some(verified), stream)
    }

    /// Drafts behind anchors that the CPU chose. `uploaded` fires once the card has them.
    pub fn draft_from(
        &mut self,
        on: &DraftTarget<'_>,
        anchors: &[Anchor],
        uploaded: Option<&Event>,
        stream: OnecatStream,
    ) -> Result<Option<DraftTicket>> {
        if anchors.is_empty() {
            return Ok(None);
        }
        self.check(anchors.len())?;
        let run = self
            .graphs
            .select_bucket(anchors.len())
            .unwrap_or(anchors.len());
        if self.anchors_under_way {
            self.anchors_read.sync()?;
        }
        let layout = self.pass.layout;
        layout.fill(&mut self.anchors, anchors, run, self.dummy_slot);
        ops_mem::memcpy_h2d_slice_async(self.pass.meta(layout.slots), &self.anchors, stream)?;
        self.anchors_read.record(stream)?;
        self.anchors_under_way = true;
        if let Some(event) = uploaded {
            event.record(stream)?;
        }
        self.launch(on, anchors.len(), None, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ring_holds_the_window_of_every_row() {
        let ring = RingShape::new(2048, 8, 8);
        assert_eq!((ring.blocks, ring.tokens()), (129, 2064));
        // What the layout program asks for: a table for two rings and the block.
        assert_eq!(ring.longest, 2 * 2064 - 1 + 8);
        assert!(ring.table_blocks * KV_BLOCK >= ring.longest);
        // The window must be in one piece in front of the block, wherever the ring starts.
        assert!(ring.tokens() - 8 >= 2048);
        // Row 7 of the block and the first position that row 0 still sees.
        assert!(ring.tokens() > 7 + 2047);
        // A verify step of 32 rows whose first draft is refused: the last row it wrote, and the first
        // position that the next block sees.
        let ring = RingShape::new(2048, 8, 32);
        assert_eq!(ring.tokens(), 2080);
        assert!(ring.tokens() > 31 + 2047 - 1);
    }

    #[test]
    fn anchors_lie_where_the_draft_packer_puts_them() {
        let layout = MetaLayout::new(8, 16);
        assert_eq!(
            layout,
            MetaLayout {
                slots: 256,
                positions: 272,
                words: 288,
                len: 304
            }
        );
        let mut out = [-9; 48];
        let anchor = Anchor {
            word: 11,
            position: 500,
            slot: 3,
        };
        layout.fill(&mut out, &[anchor], 2, 8);
        assert_eq!((out[0], out[16], out[32]), (3, 500, 11));
        // The second sequence is padding, the others stay as they are.
        assert_eq!((out[1], out[17], out[33]), (8, 1, 0));
        assert_eq!((out[2], out[18], out[34]), (-9, -9, -9));
    }
}
