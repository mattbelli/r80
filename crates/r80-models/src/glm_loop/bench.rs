// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — What the card tests of GLM-5.4 share: packs, ranks on cards, reference files, comparisons.

use std::cell::Cell;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::{
    Comm, DeviceBuffer, DeviceInfo, DevicePtr, GraphCache, OnecatStream, Session, probe_all_devices,
};
use r80_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use r80_vision::RgbImage;
use r80_weights::gguf_dequant::f16_to_f32;
use r80_weights::{LoadOptions, OnecwHeader, SafetensorsSource, WeightArena, WeightSource};

use crate::blocks::dflash2::DrafterSource;
use crate::blocks::meeting::Seat;
use crate::deepseek_v41::PipelineStageConfig;
use crate::{ModelRunner, StepInput, VisionStepInput};

use super::GlmLoopRank;

pub(super) const BLOCK: usize = 16;
/// Chunks end inside a block, so that steps start in one. The last chunk of the reference has 56 rows: ranks that
/// share a card in a test sum so few with all their threads on it at once.
pub(super) const CHUNK: usize = 626;
/// Words per sequence in a verify step.
pub(super) const DRAFTED: usize = 8;
/// Rows of a round that checks a long copy.
pub(super) const WIDE: usize = 32;

thread_local! {
    static PICKS: Cell<Option<DevicePtr>> = const { Cell::new(None) };
}

/// From now on this card's passes take these experts instead of the router's.
pub(super) fn use_picks(ids: Option<DevicePtr>) {
    PICKS.set(ids);
}

pub(super) fn picks_or(the_routers: DevicePtr) -> DevicePtr {
    PICKS.get().unwrap_or(the_routers)
}

/// A pack and the plan to run it with. With ONECAT_GLM_SOLO set, one card takes the first rank's
/// share and works without the others, which is enough to time what needs no other card.
pub(super) struct Setup {
    pub(super) pack: PathBuf,
    pub(super) tp: usize,
    pub(super) model: ModelConfig,
    pub(super) plan: SM70ExecutionPlan,
    stage: usize,
    pub(super) solo: bool,
}

impl Setup {
    pub(super) fn from_env(name: &str, max_context: usize, prefill_chunk: usize) -> Result<Self> {
        Self::for_users(2, name, max_context, prefill_chunk)
    }

    /// The same for `users` sequences at once.
    pub(super) fn for_users(
        users: usize,
        name: &str,
        max_context: usize,
        prefill_chunk: usize,
    ) -> Result<Self> {
        let pack = PathBuf::from(std::env::var(name).with_context(|| format!("{name} not set"))?);
        let mut file = std::fs::File::open(pack.join("rank0.1cw"))?;
        let header = OnecwHeader::read_from(&mut file)?;
        let tp = header.tp_size as usize;
        let cfg = EngineConfig {
            model_path: pack.clone(),
            pack_dir: pack.clone(),
            tp_size: tp,
            pp_size: header.pp_size as usize,
            pp_stage: header.reserved as usize,
            max_context,
            max_concurrency: users,
            prefill_chunk,
            block_size: BLOCK,
            strict_plan: false,
            gpu_memory_util: 0.97,
            mtp_steps: 0,
            ..EngineConfig::default()
        };
        let model = ModelConfig::from_engine_config(&cfg)?;
        let solo = std::env::var_os("ONECAT_GLM_SOLO").is_some();
        let mut devices = probe_all_devices()?;
        if solo && let Some(first) = devices.first().cloned() {
            devices = (0..tp as i32)
                .map(|device_id| DeviceInfo {
                    device_id,
                    ..first.clone()
                })
                .collect();
        }
        let plan = SM70ExecutionPlan::resolve(&cfg, &devices, &model)?;
        Ok(Self {
            pack,
            tp,
            model,
            plan,
            stage: cfg.pp_stage,
            solo,
        })
    }

    /// Runs `work` on every card that takes part.
    pub(super) fn on_cards(&self, work: impl Fn(&Card<'_>) -> Result<()> + Sync) -> Result<()> {
        on_every_card(if self.solo { 1 } else { self.tp }, work)
    }

    pub(super) fn load(&self, card: &Card<'_>) -> Result<GlmLoopRank> {
        self.load_with(card, None)
    }

    /// The model with the drafter in `drafter`.
    pub(super) fn load_with(&self, card: &Card<'_>, drafter: Option<&Path>) -> Result<GlmLoopRank> {
        let (sess, comm) = (&card.sess, card.comm.as_ref());
        let nobody = self.nobody(card)?;
        let drafter = drafter.map(|dir| DrafterSource {
            dir,
            comm: comm.or(nobody.as_ref()),
            loader_threads: 4,
        });
        // Several cards share what they hold in CPU RAM, as in the server.
        let stage = card.seat.as_ref().map(|seat| PipelineStageConfig {
            pp_recv_comm: None,
            pp_recv_peer: -1,
            pp_send: None,
            pp_stage: self.stage,
            pp_size: self.plan.pp_size,
            seat: Some(Arc::clone(seat)),
        });
        let mut runner = GlmLoopRank::new_with_pp(
            sess,
            self.arena(card)?,
            &self.model,
            &self.plan,
            card.rank,
            stage,
            drafter.as_ref(),
        )?;
        runner.link.external = true;
        if !self.solo {
            runner.warmup_comm(sess, comm, sess.compute_stream())?;
        }
        Ok(runner)
    }

    /// The first rank's files hold all shared weights: alone, it hands them on to nobody.
    fn nobody(&self, card: &Card<'_>) -> Result<Option<Comm>> {
        Ok(if self.solo {
            Comm::create_local_p2p(std::slice::from_ref(&card.sess))?.pop()
        } else {
            None
        })
    }

    pub(super) fn arena(&self, card: &Card<'_>) -> Result<WeightArena> {
        let opts = LoadOptions {
            loader_threads: 4,
            repack_qpn2: false,
            strict_plan: false,
            ..LoadOptions::default()
        };
        let nobody = self.nobody(card)?;
        let comm = card.comm.as_ref().or(nobody.as_ref());
        WeightArena::load_rank(&card.sess, comm, &self.pack, card.rank, self.tp, &opts)
    }
}

pub(super) struct Card<'a> {
    pub(super) rank: usize,
    pub(super) comm: Option<Comm>,
    /// Its place among several cards.
    pub(super) seat: Option<Arc<Seat>>,
    pub(super) sess: Session,
    pub(super) barrier: &'a Barrier,
}

impl Card<'_> {
    /// Waits for this card, then for the others.
    pub(super) fn sync(&self) -> Result<()> {
        ops_mem::stream_sync(self.sess.compute_stream())?;
        self.barrier.wait();
        Ok(())
    }

    pub(super) fn say(&self, line: &str) {
        if self.rank == 0 {
            println!("{line}");
        }
    }
}

/// Runs `work` on the first `tp` visible cards, one thread each.
pub(super) fn on_every_card(
    tp: usize,
    work: impl Fn(&Card<'_>) -> Result<()> + Sync,
) -> Result<()> {
    r80_ops::ensure_eager_cuda_module_loading();
    let sessions = (0..tp)
        .map(|device| Session::new(device as i32))
        .collect::<Result<Vec<_>, _>>()?;
    let comms: Vec<Option<Comm>> = if tp > 1 {
        let group = Comm::create_local_p2p(&sessions)?;
        group.into_iter().map(Some).collect()
    } else {
        vec![None]
    };
    let (barrier, work) = (&Barrier::new(tp), &work);
    std::thread::scope(|scope| {
        let ranks = sessions.into_iter().zip(comms).zip(Seat::of_stage(tp));
        let threads: Vec<_> = ranks
            .enumerate()
            .map(|(rank, ((sess, comm), seat))| {
                scope.spawn(move || -> Result<()> {
                    sess.bind_thread()?;
                    let started = Instant::now();
                    let result = work(&Card {
                        rank,
                        comm,
                        seat: (tp > 1).then(|| Arc::new(seat)),
                        sess,
                        barrier,
                    });
                    // The others notice only when they have waited for this rank for a minute.
                    if let Err(e) = &result {
                        let after = started.elapsed().as_secs_f64();
                        eprintln!("rank {rank} stopped after {after:.1} s: {e:#}");
                    }
                    result
                })
            })
            .collect();
        for thread in threads {
            thread.join().map_err(|_| anyhow!("a rank panicked"))??;
        }
        Ok(())
    })
}

pub(super) struct Reference {
    pub(super) file: SafetensorsSource,
    pub(super) tokens: Vec<i32>,
    pub(super) logit_rows: usize,
    /// Rotary positions on three axes, if the prompt has pictures.
    axes: Vec<[i32; 3]>,
    /// The pictures behind their first token.
    pub(super) pictures: Vec<(usize, VisionStepInput)>,
}

impl Reference {
    /// The file that the variable `name` points to.
    pub(super) fn open(name: &str) -> Result<Self> {
        let path = std::env::var(name).with_context(|| format!("{name} not set"))?;
        let file = SafetensorsSource::open(&PathBuf::from(path))?;
        let logit_rows = file.meta("logits").map_or(0, |m| m.shape[0]);
        let mut reference = Self {
            file,
            tokens: Vec::new(),
            logit_rows,
            axes: Vec::new(),
            pictures: Vec::new(),
        };
        reference.tokens = reference.ints("tokens")?;
        if reference.file.meta("pictures").is_some() {
            reference.axes = reference.ints("positions")?.as_chunks::<3>().0.to_vec();
            let spans = reference.ints("pictures")?;
            for (i, &[first, tokens, rows, cols]) in spans.as_chunks::<4>().0.iter().enumerate() {
                let picture = VisionStepInput {
                    image: Arc::new(picture(&reference.file, &format!("canvas.{i}"))?),
                    video_frames: Vec::new(),
                    content_hash: i as u64,
                    grid_thw: Some([1, rows, cols]),
                    step_token_positions: vec![-1; tokens as usize],
                };
                reference.pictures.push((first as usize, picture));
            }
        }
        Ok(reference)
    }

    /// A step like those of the engine. If the prompt has pictures, a chunk of it comes with them and with positions on
    /// three axes, and a short step says how far its sequences are shifted.
    pub(super) fn step_input(&self, parts: &[(Seq, Range<usize>)], context: usize) -> StepInput {
        let mut input = step_input(&self.tokens, parts, context);
        if self.axes.is_empty() {
            return input;
        }
        if parts.iter().all(|(_, r)| r.len() <= WIDE) {
            let shift = |r: &Range<usize>| self.axes[r.start][0] - r.start as i32;
            input.rope_pos_deltas = parts.iter().map(|(_, r)| shift(r)).collect();
            return input;
        }
        let axes = parts.iter().flat_map(|(_, r)| &self.axes[r.clone()]);
        input.mrope_positions = Some(axes.copied().collect());
        let mut before = 0;
        for (_, range) in parts {
            for (first, picture) in &self.pictures {
                let place = |position: usize| {
                    let here = range.contains(&position);
                    here.then(|| (before + position - range.start) as i32)
                };
                let mut picture = picture.clone();
                for (i, to) in picture.step_token_positions.iter_mut().enumerate() {
                    *to = place(first + i).unwrap_or(-1);
                }
                if picture.step_token_positions.iter().any(|&p| p >= 0) {
                    input.vision_inputs.push(picture);
                }
            }
            before += range.len();
        }
        input
    }

    /// A whole tensor of INT32.
    pub(super) fn ints(&self, name: &str) -> Result<Vec<i32>> {
        let bytes = self.file.read_tensor_vec(name)?;
        let values = bytes.as_chunks::<4>().0;
        Ok(values.iter().map(|b| i32::from_le_bytes(*b)).collect())
    }

    pub(super) fn bytes(&self, name: &str, ranges: &[Range<usize>]) -> Result<Vec<u8>> {
        let mut all = Vec::new();
        for r in ranges {
            all.extend(self.file.read_row_slice(name, r.start, r.len())?);
        }
        Ok(all)
    }

    pub(super) fn floats(&self, name: &str, ranges: &[Range<usize>]) -> Result<Vec<f32>> {
        let bytes = self.bytes(name, ranges)?;
        let values = bytes.as_chunks::<4>().0;
        Ok(values.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    pub(super) fn has_logits(&self, position: usize) -> bool {
        position + self.logit_rows >= self.tokens.len()
    }

    /// The logits behind the token at `position`, if the file has them.
    pub(super) fn logits(&self, position: usize) -> Result<Vec<f32>> {
        let first = self.tokens.len() - self.logit_rows;
        ensure!(position >= first, "no logits for position {position}");
        let row = position - first;
        self.floats("logits", std::slice::from_ref(&(row..row + 1)))
    }
}

/// A picture in a reference file: `[height, width, 3]` bytes.
pub(super) fn picture(file: &SafetensorsSource, name: &str) -> Result<RgbImage> {
    let meta = file.meta(name).with_context(|| format!("no '{name}'"))?;
    RgbImage::new(meta.shape[1], meta.shape[0], file.read_tensor_vec(name)?)
}

/// Relative error of every row of `width` numbers.
pub(super) fn row_errors(got: &[f32], want: &[f32], width: usize) -> Vec<f64> {
    let pairs = got.chunks_exact(width).zip(want.chunks_exact(width));
    pairs
        .map(|(got, want)| {
            let (diff, size) = got.iter().zip(want).fold((0.0, 0.0), |(d, s), (&g, &w)| {
                let (g, w) = (f64::from(g), f64::from(w));
                (d + (g - w) * (g - w), s + w * w)
            });
            (diff / size.max(f64::MIN_POSITIVE)).sqrt()
        })
        .collect()
}

/// Prints every comparison and remembers those that are out of bounds.
#[derive(Default)]
pub(super) struct Report {
    pub(super) failures: Vec<String>,
}

impl Report {
    pub(super) fn note(&mut self, ok: bool, line: String) {
        println!("{} {line}", if ok { "  " } else { "!!" });
        if !ok {
            self.failures.push(line);
        }
    }

    /// Relative error per row: the one in the middle must stay below `limit`.
    pub(super) fn rows(&mut self, what: &str, got: &[f32], want: &[f32], width: usize, limit: f64) {
        let mut errors = row_errors(got, want, width);
        errors.sort_by(f64::total_cmp);
        let at = |share: usize| errors[(errors.len() - 1) * share / 100];
        let ok = got.len() == want.len() && at(50) <= limit && at(100).is_finite();
        let line = format!(
            "{what}: error in the middle {:.5}, 99 % below {:.5}, worst {:.5}",
            at(50),
            at(99),
            at(100)
        );
        self.note(ok, line);
    }

    pub(super) fn share(&mut self, what: &str, same: usize, of: usize, least: f64) {
        let share = same as f64 / of.max(1) as f64;
        self.note(
            share >= least,
            format!("{what}: {:.3} % the same", share * 100.0),
        );
    }

    /// How far the word a card picked is from the best one, in standard deviations of the logits. The
    /// row it was picked from has the relative `error`: every logit is off by about as much.
    pub(super) fn word(&mut self, what: &str, want: &[f32], word: i32, error: f64) {
        let n = want.len() as f64;
        let mean = want.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = want
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / n;
        let best = f64::from(want.iter().copied().fold(f32::MIN, f32::max));
        let picked = usize::try_from(word).ok().and_then(|w| want.get(w));
        let gap = picked.map_or(f64::INFINITY, |&v| (best - f64::from(v)) / var.sqrt());
        let most = 0.01 + 3.0 * error;
        self.note(
            gap < most,
            format!("{what}: word {word}, {gap:.4} below the best, the row explains {most:.4}"),
        );
    }
}

/// A sequence: its state slot and the part of the block table it owns.
#[derive(Clone, Copy)]
pub(super) struct Seq {
    pub(super) slot: i32,
    pub(super) blocks_from: usize,
}

impl Seq {
    /// A sequence in state slot `slot`, whose blocks lie behind those of the slots before it.
    pub(super) fn new(slot: usize, context: usize) -> Self {
        Self {
            slot: slot as i32,
            blocks_from: slot * context.div_ceil(BLOCK),
        }
    }
}

pub(super) const FIRST: Seq = Seq {
    slot: 0,
    blocks_from: 0,
};

/// One step over a range of positions per sequence. Blocks lie scattered in memory.
pub(super) fn step_input(
    tokens: &[i32],
    parts: &[(Seq, Range<usize>)],
    context: usize,
) -> StepInput {
    let blocks = context.div_ceil(BLOCK);
    let table = parts.iter().flat_map(|(seq, _)| {
        (0..blocks).map(move |b| (seq.blocks_from + (b * 37 + 5) % blocks) as i32)
    });
    let ranges = || parts.iter().map(|(_, r)| r.clone());
    let mut starts = vec![0i32];
    starts.extend(ranges().scan(0, |end, r| {
        *end += r.len() as i32;
        Some(*end)
    }));
    let most = |f: fn(Range<usize>) -> usize| ranges().map(f).max().unwrap_or(0) as i32;
    StepInput {
        token_ids: ranges()
            .flat_map(|r| r.map(|p| tokens[p % tokens.len()]))
            .collect(),
        positions: ranges().flatten().map(|p| p as i32).collect(),
        slot_mapping: Vec::new(),
        block_table: table.collect(),
        max_blocks_per_seq: blocks as i32,
        seq_lens: ranges().map(|r| r.end as i32).collect(),
        state_slots: parts.iter().map(|(seq, _)| seq.slot).collect(),
        reset_state_slots: Vec::new(),
        logit_token_indices: Vec::new(),
        num_seqs: parts.len() as i32,
        num_tokens: starts[parts.len()],
        query_start_loc: starts,
        max_q_len: most(|r| r.len()),
        max_kv_len: most(|r| r.end),
        is_pure_decode: parts.iter().all(|(_, r)| r.len() == 1),
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        engram_lookahead: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

pub(super) fn floats(buf: &DeviceBuffer, len: usize, stream: OnecatStream) -> Result<Vec<f32>> {
    let raw: Vec<u16> = ops_mem::read_device_vec(DevicePtr::from_buf(buf), len, stream)?;
    Ok(raw.into_iter().map(f16_to_f32).collect())
}

/// Runs a captured step until its time settles and returns milliseconds per run.
pub(super) fn time_graph(card: &Card<'_>, graphs: &GraphCache, key: u64) -> Result<f64> {
    let stream = card.sess.compute_stream();
    let mut best = f64::MAX;
    for _ in 0..3 {
        card.sync()?;
        let started = Instant::now();
        for _ in 0..20 {
            graphs.launch(key, stream)?;
        }
        ops_mem::stream_sync(stream)?;
        best = best.min(started.elapsed().as_secs_f64() * 1000.0 / 20.0);
    }
    Ok(best)
}
