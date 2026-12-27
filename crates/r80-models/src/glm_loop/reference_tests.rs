// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 on real cards: every pass against what the official FP32 code computed for a small
// random model.
//
//   ONECAT_GLM_PACK        rank files of one stage of that model, packed for the cards at hand
//   ONECAT_GLM_REFERENCE   safetensors: `tokens`, `logits` of the last rows, and per pass N of the whole model
//                          `pass.N.{hidden, ffn, picks, experts}`, with the context rounded as here. With pictures in
//                          the prompt also `positions`, `pictures` (first token, tokens, rows, columns), `canvas.N`
//                          and `rows.N`
//   ONECAT_GLM_EXPERTS     rank files that hold a layer with all 256 experts, as the encoder made it
//   ONECAT_GLM_EXPERTS_REFERENCE  what its decoded weights give: `layer`, `input`, `ids`, `weights`, `output`
//   ONECAT_GLM_CARD_CONTEXT  tokens of context on the card, all others in CPU RAM (default: all on the card)

use std::collections::HashSet;
use std::hash::{DefaultHasher, Hasher};
use std::ops::Range;
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::{DeviceMutPtr, DevicePtr, GraphCache, OnecatDtype, OnecatStream};
use r80_weights::WeightSource;
use r80_weights::gguf_dequant::{f16_to_f32, f32_to_f16};

use crate::blocks::fitq_experts::{bind_fitq_layer, run_fitq_experts};
use crate::blocks::host_slab::{HostSlab, RecordRun};
use crate::{ModelRunner, StepInput};

use super::GlmLoopRank;
use super::attention::Shared;
use super::bench::{
    BLOCK, CHUNK, Card, DRAFTED, FIRST, Reference, Report, Seq, Setup, WIDE, floats, on_every_card,
    row_errors, time_graph,
};

/// The end of the reference runs through the calls the engine makes.
const TAIL: usize = 40;

/// A step as long as the ones the engine reads prompts in.
const LONG: usize = 2048;

/// What the rows from position `first` on left when one long step read them.
struct Ahead {
    first: usize,
    hidden: Vec<f32>,
    logits: Option<Vec<f32>>,
}

/// How far the row in the middle may be from the reference after this many passes. The official code
/// with every result rounded to FP16 moves by 0.6 % in the first pass and by 3.3 % in eight: rows of
/// the context in 4 bits turn a tiny difference into a whole step. Sums in 8 bits are such differences
/// too, of 0.6 % each. The distance to a model without any rounding hardly knows them: 14.3 % after
/// eight passes instead of 14.2 %.
pub(super) fn limit(passes: usize, sums_in_8_bits: bool) -> f64 {
    let (each, most) = if sums_in_8_bits {
        (0.012, 0.06)
    } else {
        (0.008, 0.045)
    };
    (each * passes as f64).min(most)
}

/// Rows of short steps next to the same rows read ahead. Rounding to FP16 alone moves the random model
/// by 1 % in eight passes, and by 10 % where it tips a near tie between two experts, as in every
/// fourth row. So only the middle of several rows says something.
#[derive(Default)]
struct Rows {
    got: Vec<f32>,
    want: Vec<f32>,
}

/// One rank on its way through the reference.
struct Walk<'a> {
    card: &'a Card<'a>,
    reference: &'a Reference,
    runner: GlmLoopRank,
    context: usize,
    /// The number the stage's first pass has in the whole model.
    first_pass: usize,
    /// The loop's gate changes what the stage's last pass left.
    ends_on_gate: bool,
    ahead: Vec<Ahead>,
    report: Report,
}

impl Walk<'_> {
    fn stream(&self) -> OnecatStream {
        self.card.sess.compute_stream()
    }

    fn lead(&self) -> bool {
        self.card.rank == 0
    }

    /// Hands a later stage what the stage before it would send.
    fn feed(&self, ranges: &[Range<usize>]) -> Result<()> {
        if self.runner.is_first_stage() {
            return Ok(());
        }
        let name = format!("pass.{}.hidden", self.first_pass - 1);
        let rows = self.reference.floats(&name, ranges)?;
        let rows: Vec<u16> = rows.into_iter().map(f32_to_f16).collect();
        self.runner.link.set_received(&rows, self.stream())?;
        ops_mem::stream_sync(self.stream())
    }

    fn input(&self, parts: &[(Seq, Range<usize>)]) -> Result<StepInput> {
        let ranges: Vec<_> = parts.iter().map(|(_, r)| r.clone()).collect();
        self.feed(&ranges)?;
        Ok(self.reference.step_input(parts, self.context))
    }

    fn limit_behind(&self, passes: usize) -> f64 {
        // Rows of pictures are 2.7 times smaller than those of words behind the first attention of the
        // random model, so the same noise is that much larger next to them.
        let small_rows = if self.reference.pictures.is_empty() {
            1.0
        } else {
            2.0
        };
        small_rows * limit(passes, self.runner.sums_in_8_bits)
    }

    /// For what the last pass left.
    fn limit(&self) -> f64 {
        self.limit_behind(self.runner.schedule.passes.len())
    }

    fn compare_residual(&mut self, what: &str, want: &[f32], passes: usize) -> Result<()> {
        if self.lead() {
            let (stream, width) = (self.stream(), self.runner.dims.hidden);
            let got = floats(&self.runner.buf.residual, want.len(), stream)?;
            let limit = self.limit_behind(passes);
            self.report.rows(what, &got, want, width, limit);
        }
        Ok(())
    }

    /// Runs a chunk block by block and compares after each.
    fn every_block(&mut self, range: Range<usize>) -> Result<()> {
        let (card, stream) = (self.card, self.stream());
        let input = self.input(&[(FIRST, range.clone())])?;
        self.runner.prepare_step(&card.sess, &input, stream)?;
        let (comm, dims) = (card.comm.as_ref(), input.forward_dims());
        let step = self.runner.whole_step(&card.sess, comm, dims, stream);
        self.runner.open_stage(&step)?;
        let mut shared = Shared::default();
        let rows = std::slice::from_ref(&range);
        for i in 0..self.runner.schedule.passes.len() {
            let pass = self.runner.schedule.passes[i];
            let name = format!("pass.{}", self.first_pass + i);
            let say = |what: &str| format!("{name} {what} of {range:?}");
            let hidden = self.reference.floats(&format!("{name}.hidden"), rows)?;
            let ffn = self.reference.floats(&format!("{name}.ffn"), rows)?;
            let behind_attention: Vec<f32> = hidden.iter().zip(&ffn).map(|(h, f)| h - f).collect();

            self.runner.attention_block(i, &mut shared, &step)?;
            if pass.searches && range.end > self.runner.dims.index_topk && self.lead() {
                self.compare_picks(&name, &range, self.runner.picks_of(&pass, &step))?;
            }
            self.compare_residual(&say("attention"), &behind_attention, i + 1)?;
            self.runner.ffn_block(i, &step)?;
            self.compare_experts(&name, &range)?;
            self.compare_residual(&say("experts"), &hidden, i + 1)?;
            if pass.closes_cycle {
                self.runner.close_cycle(i, &step)?;
            }
        }
        Ok(())
    }

    /// Only rows with a longer context than the list make a choice.
    fn compare_picks(
        &mut self,
        name: &str,
        range: &Range<usize>,
        picks: DeviceMutPtr,
    ) -> Result<()> {
        let keep = self.runner.dims.index_topk;
        let choosing = range.start.max(keep)..range.end;
        let from = picks.byte_add((choosing.start - range.start) * keep * 4);
        let ours: Vec<i32> =
            ops_mem::read_device_vec(from.into(), choosing.len() * keep, self.stream())?;
        let name = format!("{name}.picks");
        let theirs = self
            .reference
            .bytes(&name, std::slice::from_ref(&choosing))?;
        let theirs = theirs.as_chunks::<2>().0;
        let mut same = 0;
        for (ours, theirs) in ours.chunks_exact(keep).zip(theirs.chunks_exact(keep)) {
            let theirs: HashSet<i32> = theirs
                .iter()
                .map(|b| i32::from(i16::from_le_bytes(*b)))
                .collect();
            let ours: HashSet<i32> = ours.iter().copied().collect();
            same += ours.intersection(&theirs).count();
        }
        self.report.share(&name, same, choosing.len() * keep, 0.98);
        Ok(())
    }

    fn compare_experts(&mut self, name: &str, range: &Range<usize>) -> Result<()> {
        let name = format!("{name}.experts");
        if !self.lead() || self.reference.file.meta(&name).is_none() {
            return Ok(());
        }
        let k = self.runner.dims.top_k;
        let ids = self.runner.buf.read(self.runner.buf.ffn.ids);
        let ours: Vec<i32> = ops_mem::read_device_vec(ids, range.len() * k, self.stream())?;
        let theirs = self.reference.bytes(&name, std::slice::from_ref(range))?;
        let theirs: Vec<i32> = theirs
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let same = ours
            .chunks_exact(k)
            .zip(theirs.chunks_exact(k))
            .map(|(ours, theirs)| ours.iter().filter(|id| theirs.contains(id)).count())
            .sum();
        self.report.share(&name, same, ours.len(), 0.97);
        Ok(())
    }

    /// Reads a range in one step, compares its rows from `keep` on with the reference and keeps them.
    fn read_ahead(&mut self, seq: Seq, range: Range<usize>, keep: usize) -> Result<()> {
        let rows: Vec<i32> = (keep - range.start..range.len())
            .map(|r| r as i32)
            .collect();
        // There is room for the logits of a few rows only, so the step runs once per group.
        let mut logits: Option<Vec<f32>> = None;
        for group in rows.chunks(self.runner.dims.max_batch) {
            if let Some(more) = self.plain_step(seq, range.clone(), group)? {
                logits.get_or_insert_default().extend(more);
            }
        }
        let width = self.runner.dims.hidden;
        let mut hidden = floats(
            &self.runner.buf.residual,
            range.len() * width,
            self.stream(),
        )?;
        hidden.drain(..(keep - range.start) * width);
        let kept = keep..range.end;
        let what = format!("rows {kept:?} in one step");
        if self.lead() && !self.ends_on_gate {
            let last = self.first_pass + self.runner.schedule.passes.len() - 1;
            let name = format!("pass.{last}.hidden");
            let want = self.reference.floats(&name, std::slice::from_ref(&kept))?;
            let limit = self.limit();
            self.report.rows(&what, &hidden, &want, width, limit);
        }
        if let Some(got) = &logits
            && self.reference.has_logits(keep)
        {
            let mut want = Vec::with_capacity(got.len());
            for position in kept {
                want.extend(self.reference.logits(position)?);
            }
            let width = want.len() / rows.len();
            let limit = self.limit();
            self.report
                .rows(&format!("logits of {what}"), got, &want, width, limit);
        }
        self.ahead.push(Ahead {
            first: keep,
            hidden,
            logits,
        });
        Ok(())
    }

    /// The rows of `range` among those kept, `width` numbers each.
    fn kept<'k>(
        &'k self,
        range: &Range<usize>,
        width: usize,
        numbers: fn(&Ahead) -> Option<&[f32]>,
    ) -> Result<&'k [f32]> {
        self.ahead
            .iter()
            .filter(|a| a.first <= range.start)
            .find_map(|a| {
                numbers(a)?.get((range.start - a.first) * width..(range.end - a.first) * width)
            })
            .with_context(|| format!("nobody read the rows {range:?} ahead"))
    }

    fn kept_logits(&self, position: usize) -> Result<&[f32]> {
        let range = position..position + 1;
        self.kept(&range, self.words(), |a| a.logits.as_deref())
    }

    /// Adds the rows that a whole step left.
    fn add_rows(&self, rows: &mut Rows, parts: &[(Seq, Range<usize>)]) -> Result<()> {
        let width = self.runner.dims.hidden;
        let before = rows.want.len();
        for (_, range) in parts {
            rows.want
                .extend_from_slice(self.kept(range, width, |a| Some(&a.hidden))?);
        }
        let len = rows.want.len() - before;
        if self.lead() {
            rows.got
                .extend(floats(&self.runner.buf.residual, len, self.stream())?);
        }
        Ok(())
    }

    /// Adds the logits of the row at `position`, the first of `got`.
    fn add_logits(&self, rows: &mut Rows, got: Option<Vec<f32>>, position: usize) -> Result<()> {
        if let Some(got) = got {
            let want = self.kept_logits(position)?;
            rows.got.extend_from_slice(&got[..want.len()]);
            rows.want.extend_from_slice(want);
        }
        Ok(())
    }

    fn compare(&mut self, what: &str, hidden: &Rows, logits: &Rows) {
        // Sums in 16 bits show whether the code is right, those in 8 bits have a noise of their own.
        let limit = if self.runner.sums_in_8_bits {
            0.06
        } else {
            0.03
        };
        if self.lead() {
            let width = self.runner.dims.hidden;
            self.report
                .rows(what, &hidden.got, &hidden.want, width, limit);
        }
        if !logits.got.is_empty() {
            let (what, width) = (format!("logits, {what}"), self.words());
            self.report
                .rows(&what, &logits.got, &logits.want, width, limit);
        }
    }

    /// The logits of the first `rows` rows of the last step, on the first rank.
    fn read_logits(&mut self, rows: usize) -> Result<Option<Vec<f32>>> {
        if !self.runner.is_last_stage() {
            return Ok(None);
        }
        let stream = self.stream();
        let comm = self.card.comm.as_ref();
        let from = self.runner.gather_full_logits(comm, rows as i32, stream)?;
        if !self.lead() {
            ops_mem::stream_sync(stream)?;
            return Ok(None);
        }
        let head = &self.runner.lm_head;
        let len = rows * head.vocab_size as usize;
        let raw: Vec<u16> = ops_mem::read_device_vec(DevicePtr::from_raw(from), len, stream)?;
        // Three cards pad the vocabulary to get equal shares.
        let words = raw
            .chunks_exact(head.vocab_size as usize)
            .flat_map(|row| &row[..self.words()]);
        Ok(Some(words.map(|&v| f16_to_f32(v)).collect()))
    }

    fn words(&self) -> usize {
        self.runner.lm_head.unpadded_vocab_size as usize
    }

    /// One step over a range, with the logits of some of its rows on the first rank.
    fn plain_step(
        &mut self,
        seq: Seq,
        range: Range<usize>,
        rows: &[i32],
    ) -> Result<Option<Vec<f32>>> {
        let (card, stream) = (self.card, self.stream());
        let input = self.input(&[(seq, range.clone())])?;
        self.runner.prepare_step(&card.sess, &input, stream)?;
        let (comm, dims) = (card.comm.as_ref(), input.forward_dims());
        self.runner
            .forward_prepared(&card.sess, comm, dims, Some(rows), stream)?;
        self.read_logits(rows.len())
    }

    /// Sends the context of `FIRST` and the rows of slot `kept` to CPU RAM and wipes them on the
    /// card. They come back to the blocks of `to` and to the slot behind `kept`. Before, all cards
    /// compare what they hold. The second half of the blocks goes to the last ones of the cache instead,
    /// which nobody uses.
    fn through_ram(&mut self, to: Seq, kept: usize) -> Result<()> {
        const SPARE: usize = 3;
        let (stream, view) = (self.stream(), self.runner.host_tier_view());
        let count = self.context.div_ceil(BLOCK);
        let run = |card, host, count| RecordRun { card, host, count };
        let seat = self.card.seat.as_deref();
        for (what, rows, count, from, to) in [
            (
                "blocks",
                view.blocks,
                count,
                FIRST.blocks_from,
                to.blocks_from,
            ),
            ("kept slots", view.snapshots, 1, kept, kept + 1),
        ] {
            if let Some(seat) = seat {
                let own = HostSlab::alloc(rows.clone(), count, None)?;
                own.save(run(from, 0, count), stream)?;
                ops_mem::stream_sync(stream)?;
                let held: Vec<u64> = own.common_rows().map(fingerprint).collect();
                let all = seat.meet(held)?;
                let other = |row: &usize| all.iter().any(|card| card[*row] != all[0][*row]);
                let differ = (0..all[0].len()).filter(other).count();
                let line = format!(
                    "all cards hold the same {what}, bit for bit ({differ} of {} arrays differ)",
                    all[0].len()
                );
                self.report.note(differ == 0, line);
            }
            let ram = HostSlab::alloc(rows.clone(), count + SPARE, seat)?;
            let zeros = HostSlab::alloc(rows, count, None)?;
            let half = if what == "blocks" { count / 2 } else { count };
            let (rest, stand_in) = (count - half, self.runner.usable_kv_blocks());
            let second = |card| run(card + half, stand_in - rest, rest);
            if rest > 0 {
                ensure!(to + count + rest <= stand_in, "no blocks are left");
                ram.save_to_blocks(second(from), stream)?;
            }
            // Every card saves its part before any of them looks for all of it.
            ram.save(run(from, SPARE, half), stream)?;
            self.card.sync()?;
            zeros.load(run(from, 0, count), stream)?;
            ram.load(run(to, SPARE, half), stream)?;
            if rest > 0 {
                ram.load_from_blocks(second(to), stream)?;
            }
            self.card.sync()?;
            // Freeing pinned memory waits until every card is idle. A card that has begun the next step would
            // wait in its first sum for one that still frees: all of them free first.
            drop((ram, zeros));
            self.card.sync()?;
        }
        self.runner
            .note_host_moves(&[(kept, SPARE)], &[(kept + 1, SPARE)], true)
    }

    /// Checks a long copy in one captured step: at first one whose words are wrong from the second on,
    /// which must change nothing for the first word and for anyone after it, then the right one.
    fn wide_round(&mut self, at: usize) -> Result<()> {
        const KEY: u64 = 1;
        let (card, stream) = (self.card, self.stream());
        let graphs = GraphCache::new(&card.sess)?;
        let dims = self.runner.prepare_verify_capture(1, WIDE, stream)?;
        capture(card, &mut self.runner, &graphs, KEY, dims)?;
        let elsewhere = 100..99 + WIDE;
        let width = self.runner.dims.hidden;
        let mut first_rows = Vec::new();
        for wrong in [true, false] {
            let part = (FIRST, at..at + WIDE);
            let mut input = self.input(std::slice::from_ref(&part))?;
            if wrong {
                input.token_ids[1..].copy_from_slice(&self.reference.tokens[elsewhere.clone()]);
                self.feed(&[at..at + 1, elsewhere.clone()])?;
            }
            self.runner.prepare_verify_replay(&input, 1, WIDE, stream)?;
            graphs.launch(KEY, stream)?;
            let (mut hidden, no_logits) = (Rows::default(), Rows::default());
            if wrong {
                self.add_rows(&mut hidden, &[(FIRST, at..at + 1)])?;
            } else {
                self.add_rows(&mut hidden, &[part])?;
                self.compare(&format!("a round of {WIDE} rows"), &hidden, &no_logits);
            }
            first_rows.push(hidden.got.into_iter().take(width).collect::<Vec<f32>>());
        }
        if self.lead() {
            let what = "its first row with wrong words behind it";
            self.report
                .rows(what, &first_rows[0], &first_rows[1], width, 1e-3);
        }
        let ms = time_graph(card, &graphs, KEY)?;
        card.say(&format!(
            "   captured step of 1 x {WIDE} tokens: {ms:.3} ms"
        ));
        // The same once more with wrong drafts, for the steps that follow.
        let mut input = self.input(&[(FIRST, at..at + WIDE)])?;
        input.token_ids[1..].copy_from_slice(&self.reference.tokens[elsewhere.clone()]);
        self.feed(&[at..at + 1, elsewhere])?;
        self.runner.prepare_verify_replay(&input, 1, WIDE, stream)?;
        graphs.launch(KEY, stream)?;
        card.sync()
    }

    /// The words a captured verify step agreed on, against the logits of the rows read ahead. The
    /// last `rows` of `hidden` are those of the step.
    fn compare_words(&mut self, hidden: &Rows, rows: usize, first: Range<usize>) -> Result<()> {
        if !self.runner.is_last_stage() {
            return Ok(());
        }
        let (stream, comm) = (self.stream(), self.card.comm.as_ref());
        let words: Vec<i32> = if let Some(fused) = self.runner.verify_tokens_buf() {
            ops_mem::read_device_vec(DevicePtr::from_buf(fused), rows, stream)?
        } else {
            let out = self.card.sess.alloc_zeroed(rows * 4, stream)?;
            let to = DeviceMutPtr::from_buf(&out).as_typed_mut_ptr::<i32>();
            self.runner
                .greedy_argmax_prepared(comm, rows as i32, to, stream)?;
            ops_mem::read_device_vec(DevicePtr::from_buf(&out), rows, stream)?
        };
        if self.lead() {
            let width = self.runner.dims.hidden;
            let step = hidden.got.len() - rows * width..;
            let errors = row_errors(&hidden.got[step.clone()], &hidden.want[step], width);
            for ((position, &word), error) in first.zip(&words).zip(errors) {
                let want = self.kept_logits(position)?.to_vec();
                let what = format!("checked word, position {position}");
                self.report.word(&what, &want, word, error);
            }
        }
        Ok(())
    }
}

fn fingerprint(bytes: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write(bytes);
    hasher.finish()
}

pub(super) fn capture(
    card: &Card<'_>,
    runner: &mut GlmLoopRank,
    graphs: &GraphCache,
    key: u64,
    dims: crate::GraphCaptureDims,
) -> Result<()> {
    let (sess, comm, stream) = (&card.sess, card.comm.as_ref(), card.sess.compute_stream());
    runner.forward_prepared(sess, comm, dims, None, stream)?;
    card.sync()?;
    graphs.begin_capture(stream)?;
    runner.forward_prepared(sess, comm, dims, None, stream)?;
    graphs.end_capture(key, stream)?;
    runner.set_verifying(false);
    card.sync()
}

fn walk_the_reference(setup: &Setup, reference: &Reference, card: &Card<'_>) -> Result<Report> {
    const DECODE: u64 = 1;
    const VERIFY: u64 = 2;
    let spec = setup.model.glm_loop.as_ref().context("not a GLM config")?;
    let runner = setup.load(card)?;
    let first = runner.stage_layer_range().0;
    let looped = spec.loop_range();
    ensure!(
        first <= looped.start,
        "the reference has no input for a stage behind the loop"
    );
    let context = setup.plan.max_context;
    let (blocks, on_card) = (runner.usable_kv_blocks(), runner.cache.blocks_on_card());
    card.say(&format!(
        "{on_card} of {blocks} blocks have their rows on_card"
    ));
    let ends_on_gate = runner
        .schedule
        .passes
        .last()
        .is_some_and(|p| p.closes_cycle);
    let mut walk = Walk {
        card,
        reference,
        runner,
        context,
        first_pass: first,
        ends_on_gate,
        ahead: Vec::new(),
        report: Report::default(),
    };
    let (sess, stream) = (&card.sess, card.sess.compute_stream());
    let second = Seq::new(1, context);
    let mut at = reference.tokens.len() - TAIL;
    // At first with the official rows of the pictures, so that only what happens to them is compared.
    if let Some(pictures) = &mut walk.runner.pictures {
        for (n, (_, picture)) in reference.pictures.iter().enumerate() {
            let rows = 0..picture.step_token_positions.len();
            let rows = reference.floats(&format!("rows.{n}"), std::slice::from_ref(&rows))?;
            let rows: Vec<u16> = rows.into_iter().map(f32_to_f16).collect();
            pictures.keep(picture, &rows)?;
        }
    }
    for start in (0..at).step_by(CHUNK) {
        walk.every_block(start..(start + CHUNK).min(at))?;
    }
    if let Some(pictures) = &mut walk.runner.pictures {
        pictures.forget();
    }
    // The rows read ahead stay in the context: nobody may look past its own position. The number of
    // rows decides how the cards sum: few or many, odd or even.
    let mut behind = 300;
    // Only behind other rows does a long step search: at the start everybody reads all there is.
    walk.plain_step(second, 0..CHUNK, &[])?;
    walk.read_ahead(second, CHUNK..at, at - TAIL)?;
    for end in [LONG, behind + TAIL] {
        walk.read_ahead(second, 0..end, end - TAIL)?;
    }
    walk.read_ahead(FIRST, at..at + TAIL, at)?;
    walk.wide_round(at)?;

    let (mut hidden, mut logits) = (Rows::default(), Rows::default());
    for _ in 0..4 {
        let got = walk.plain_step(FIRST, at..at + 1, &[0])?;
        walk.add_rows(&mut hidden, &[(FIRST, at..at + 1)])?;
        walk.add_logits(&mut logits, got, at)?;
        at += 1;
    }
    walk.compare("one token at a time", &hidden, &logits);

    let graphs = GraphCache::new(sess)?;
    let dims = walk.runner.prepare_graph_capture(sess, 2, stream)?;
    capture(card, &mut walk.runner, &graphs, DECODE, dims)?;
    let dims = walk.runner.prepare_verify_capture(2, DRAFTED, stream)?;
    capture(card, &mut walk.runner, &graphs, VERIFY, dims)?;
    let (mut hidden, mut logits) = (Rows::default(), Rows::default());
    for _ in 0..4 {
        let parts = [(FIRST, at..at + 1), (second, behind..behind + 1)];
        let input = walk.input(&parts)?;
        walk.runner.prepare_graph_replay(sess, &input, 2, stream)?;
        graphs.launch(DECODE, stream)?;
        walk.add_rows(&mut hidden, &parts)?;
        let got = walk.read_logits(1)?;
        walk.add_logits(&mut logits, got, at)?;
        (at, behind) = (at + 1, behind + 1);
    }
    walk.compare("captured steps of two sequences", &hidden, &logits);
    let (mut hidden, mut logits) = (Rows::default(), Rows::default());
    for _ in 0..2 {
        let parts = [
            (FIRST, at..at + DRAFTED),
            (second, behind..behind + DRAFTED),
        ];
        let input = walk.input(&parts)?;
        walk.runner
            .prepare_verify_replay(&input, 2, DRAFTED, stream)?;
        graphs.launch(VERIFY, stream)?;
        walk.add_rows(&mut hidden, &parts)?;
        walk.compare_words(&hidden, 2 * DRAFTED, at..at + DRAFTED)?;
        let rows = (2 * DRAFTED) as i32;
        walk.runner
            .materialize_verify_logits_fp16(sess, rows, stream)?;
        let got = walk.read_logits(1)?;
        walk.add_logits(&mut logits, got, at)?;
        (at, behind) = (at + DRAFTED, behind + DRAFTED);
    }
    walk.compare("captured checks of drafts", &hidden, &logits);
    // One sequence alone in a step captured for two.
    let input = walk.input(&[(FIRST, at..at + DRAFTED)])?;
    walk.runner
        .prepare_verify_replay(&input, 2, DRAFTED, stream)?;
    graphs.launch(VERIFY, stream)?;
    let (mut hidden, no_logits) = (Rows::default(), Rows::default());
    walk.add_rows(&mut hidden, &[(FIRST, at..at + DRAFTED)])?;
    walk.compare("a check with a free place", &hidden, &no_logits);

    // A kept window brings a sequence back to where it was, in another slot too.
    at += DRAFTED;
    if walk.runner.num_gdn_prefix_slots() > 1 {
        let kept = walk.runner.gdn_prefix_slot_start();
        walk.runner.save_gdn_states(&[(FIRST.slot, kept)], stream)?;
        let once = walk.plain_step(FIRST, at..at + 3, &[2])?;
        walk.runner
            .restore_gdn_states(&[(kept, second.slot)], stream)?;
        let moved = Seq {
            slot: second.slot,
            ..FIRST
        };
        let again = walk.plain_step(moved, at..at + 3, &[2])?;
        if once.is_some() {
            let line = "a resumed sequence gives the same logits".to_string();
            walk.report.note(once == again, line);
        }

        walk.through_ram(second, kept as usize)?;
        walk.runner
            .restore_gdn_states(&[(kept + 1, second.slot)], stream)?;
        let again = walk.plain_step(second, at..at + 3, &[2])?;
        if once.is_some() {
            let line = "a sequence back from CPU RAM gives the same logits".to_string();
            walk.report.note(once == again, line);
        }
        let mut hidden = Rows::default();
        walk.add_rows(&mut hidden, &[(second, at..at + 3)])?;
        walk.compare(
            "three tokens of a sequence back from CPU RAM",
            &hidden,
            &no_logits,
        );
    }
    for (name, key) in [("2 x 1 token", DECODE), ("2 x 8 tokens", VERIFY)] {
        let ms = time_graph(card, &graphs, key)?;
        card.say(&format!("   captured step of {name}: {ms:.3} ms"));
    }
    Ok(walk.report)
}

#[test]
#[ignore = "needs GPUs, a packed reference model and its reference"]
fn every_pass_matches_the_reference_gpu() -> Result<()> {
    let setup = Setup::from_env("ONECAT_GLM_PACK", 4096, LONG)?;
    let reference = Reference::open("ONECAT_GLM_REFERENCE")?;
    on_every_card(setup.tp, |card| {
        let report = walk_the_reference(&setup, &reference, card)?;
        ensure!(
            report.failures.is_empty(),
            "{} comparisons are out of bounds, the first: {}",
            report.failures.len(),
            report.failures[0]
        );
        Ok(())
    })
}

/// A layer as it came out of the encoder: the cards' shares of its experts add up to what the decoded weights give.
#[test]
#[ignore = "needs GPUs, a packed layer with all experts, and what its decoded weights give"]
fn encoded_experts_match_their_weights_gpu() -> Result<()> {
    const HALF: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP16;
    let setup = Setup::from_env("ONECAT_GLM_EXPERTS", 4096, LONG)?;
    let reference = Reference::open("ONECAT_GLM_EXPERTS_REFERENCE")?;
    let (experts, hidden) = (setup.model.num_experts, setup.model.hidden_size);
    let (ids, top_k) = (reference.ints("ids")?, setup.model.num_experts_per_tok);
    let layer = reference.ints("layer")?[0];
    let total = Mutex::new(Vec::new());
    on_every_card(setup.tp, |card| {
        let (sess, stream) = (&card.sess, card.sess.compute_stream());
        let arena = setup.arena(card)?;
        let lp = format!("layers.{layer}");
        let weights = bind_fitq_layer(sess, &arena, &lp, experts as i32, stream)?;
        let mut report = Report::default();
        for tokens in [1, DRAFTED, WIDE, 64, 512, LONG] {
            let range = 0..tokens;
            let rows = std::slice::from_ref(&range);
            let input = reference.floats("input", rows)?;
            let input: Vec<u16> = input.into_iter().map(f32_to_f16).collect();
            let (n, h, k) = (tokens as i32, hidden as i32, top_k as i32);
            let work = sess.alloc_buffer(weights.workspace_bytes(n, h, k, experts as i32)?)?;
            let d_input = sess.alloc_buffer(input.len() * 2)?;
            d_input.copy_from_host_slice(&input, stream)?;
            let d_ids = sess.alloc_buffer(tokens * top_k * 4)?;
            d_ids.copy_from_host_slice(&ids[..tokens * top_k], stream)?;
            let d_weights = sess.alloc_buffer(tokens * top_k * 4)?;
            d_weights.copy_from_host_slice(&reference.floats("weights", rows)?, stream)?;
            let output = sess.alloc_buffer(input.len() * 2)?;
            run_fitq_experts(
                sess,
                &weights,
                DevicePtr::from_buf(&d_input),
                DevicePtr::from_buf(&d_ids),
                DevicePtr::from_buf(&d_weights),
                DeviceMutPtr::from_buf(&output),
                HALF,
                DeviceMutPtr::from_buf(&work),
                work.len(),
                n,
                experts as i32,
                k,
                h,
                0.0,
                None,
                stream,
            )?;
            let share = floats(&output, input.len(), stream)?;
            let locked = || total.lock().map_err(|_| anyhow!("a rank panicked"));
            {
                let mut total = locked()?;
                total.resize(share.len(), 0.0f32);
                total.iter_mut().zip(&share).for_each(|(t, s)| *t += s);
            }
            card.sync()?;
            if card.rank == 0 {
                let got = std::mem::take(&mut *locked()?);
                let want = reference.floats("output", rows)?;
                // Inputs are rounded to 8 bits, in front of both matrices: 1.9 % on real states. A wrong expert
                // is more than 30 % of a row.
                let what = format!("layer {layer}, {tokens} tokens");
                report.rows(&what, &got, &want, hidden, 0.03);
            }
            card.sync()?;
        }
        ensure!(report.failures.is_empty(), "the experts are out of bounds");
        Ok(())
    })
}
