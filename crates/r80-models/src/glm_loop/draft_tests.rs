// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4's drafter on real cards: first with the hidden states of the reference, then
// behind the model itself, called the way the engine calls it.
//
//   ONECAT_GLM_PACK      the whole small random model of `reference_tests` on one stage
//   ONECAT_GLM_DRAFTER   its drafter, packed for as many cards
//   ONECAT_GLM_DRAFTS    safetensors with what the published math gives with the 8-bit weights of the pack:
//                        `tokens`, `taps` [tokens, taps * hidden] FP16, `anchors` and per anchor A
//                        `atA.{final, sway, path, margin, share}`. `sway` is how far rounding alone moves
//                        `final`, `margin` the change of the scores that gives another word, `share` the
//                        least and most certainty if they change by 0.15.

use std::ops::Range;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::{DeviceMutPtr, DevicePtr, GraphCache, OnecatStream};
use r80_weights::gguf_dequant::f16_to_f32;

use crate::ModelRunner;
use crate::blocks::Drafts;
use crate::blocks::Draw;
use crate::blocks::dflash2::Anchor;

use super::GlmLoopRank;
use super::bench::{
    CHUNK, Card, DRAFTED, FIRST, Reference, Report, Seq, Setup, WIDE, on_every_card, step_input,
    time_graph,
};
use super::reference_tests::limit;

const DRAFTS: usize = DRAFTED - 1;
/// The drafter keeps its residual stream in BF16. How far that alone moves its last hidden states depends
/// on the place: by 1.3 to 3.2 %. The cards, which round in another order, were off by up to 1.4 times
/// as much.
const ROUNDING: f64 = 2.0;
/// Two paths may part where a smaller change of the scores is enough for it. The scores of the random
/// model lie close together.
const CLOSE: f32 = 0.1;

fn seeded(seed: u64) -> Draw {
    Draw {
        temperature: 1.0,
        top_p: 1.0,
        seed,
    }
}

struct Drafting<'a> {
    card: &'a Card<'a>,
    wanted: &'a Reference,
    runner: GlmLoopRank,
    context: usize,
    report: Report,
}

impl Drafting<'_> {
    fn stream(&self) -> OnecatStream {
        self.card.sess.compute_stream()
    }

    fn lead(&self) -> bool {
        self.card.rank == 0
    }

    /// Writes context rows from the hidden states of the reference.
    fn feed(&mut self, seq: Seq, range: Range<usize>) -> Result<()> {
        let (sess, stream) = (&self.card.sess, self.stream());
        for start in range.clone().step_by(CHUNK) {
            let part = start..(start + CHUNK).min(range.end);
            let input = step_input(&self.wanted.tokens, &[(seq, part.clone())], self.context);
            self.runner.prepare_step(sess, &input, stream)?;
            let joined = self.wanted.bytes("taps", std::slice::from_ref(&part))?;
            let joined: Vec<u16> = joined
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            let hidden = self.runner.dims.hidden;
            let drafter = self.runner.drafter.as_ref().context("no drafter")?;
            let ids = drafter.target_layer_ids();
            let residual = &self.runner.buf.residual;
            for (column, &pass) in ids.iter().enumerate() {
                let rows: Vec<u16> = joined
                    .chunks_exact(ids.len() * hidden)
                    .flat_map(|row| &row[column * hidden..(column + 1) * hidden])
                    .copied()
                    .collect();
                residual.copy_from_host_slice(&rows, stream)?;
                ops_mem::stream_sync(stream)?;
                let from = DevicePtr::from_buf(residual);
                drafter.tap(pass, from, 0, part.len() as i32, stream)?;
            }
            let scratch = self.runner.buf.scratch();
            drafter.commit(
                sess,
                &self.runner.step_io,
                part.len() as i32,
                scratch,
                stream,
            )?;
        }
        Ok(())
    }

    /// Runs the model over a range, which writes the context rows as well. The drafter must have seen
    /// the hidden states of the reference.
    fn read(&mut self, seq: Seq, range: Range<usize>) -> Result<()> {
        let (card, stream) = (self.card, self.stream());
        for start in range.clone().step_by(CHUNK) {
            let part = start..(start + CHUNK).min(range.end);
            let input = step_input(&self.wanted.tokens, &[(seq, part.clone())], self.context);
            self.runner.prepare_step(&card.sess, &input, stream)?;
            let (comm, dims) = (card.comm.as_ref(), input.forward_dims());
            self.runner
                .forward_prepared(&card.sess, comm, dims, Some(&[]), stream)?;
            if self.lead() {
                self.compare_taps(&part)?;
            }
        }
        Ok(())
    }

    fn compare_taps(&mut self, part: &Range<usize>) -> Result<()> {
        let drafter = self.runner.drafter.as_ref().context("no drafter")?;
        let (hidden, taps) = (self.runner.dims.hidden, drafter.target_layer_ids().to_vec());
        let want = self.wanted.bytes("taps", std::slice::from_ref(part))?;
        let want = want.as_chunks::<2>().0;
        let from = DevicePtr::from_buf(drafter.taps());
        let got: Vec<u16> = ops_mem::read_device_vec(from, want.len(), self.stream())?;
        let (got, want): (Vec<f32>, Vec<f32>) = got
            .iter()
            .zip(want)
            .map(|(&g, &w)| (f16_to_f32(g), f16_to_f32(u16::from_le_bytes(w))))
            .unzip();
        for (column, pass) in taps.iter().enumerate() {
            let pick = |all: &[f32]| -> Vec<f32> {
                all.chunks_exact(hidden)
                    .skip(column)
                    .step_by(taps.len())
                    .flatten()
                    .copied()
                    .collect()
            };
            let what = format!("hidden states behind pass {pass}, rows {part:?}");
            let limit = limit(pass + 1, self.runner.sums_in_8_bits);
            self.report
                .rows(&what, &pick(&got), &pick(&want), hidden, limit);
        }
        Ok(())
    }

    fn anchor(&self, seq: Seq, at: usize) -> Anchor {
        Anchor {
            word: self.wanted.tokens[at],
            position: at as i32,
            slot: seq.slot,
        }
    }

    fn draft(&mut self, anchors: &[Anchor]) -> Result<Drafts> {
        let (card, stream) = (self.card, self.stream());
        let drafts = self
            .runner
            .draft_now(&card.sess, card.comm.as_ref(), anchors, stream)?;
        self.card.sync()?;
        Ok(drafts)
    }

    /// How far the hidden states behind `at` may be from the reference.
    fn rounding(&self, at: usize) -> Result<f64> {
        let rows = 0..DRAFTS;
        let mut sway = self
            .wanted
            .floats(&format!("at{at}.sway"), std::slice::from_ref(&rows))?;
        sway.sort_by(f32::total_cmp);
        Ok(ROUNDING * f64::from(sway[DRAFTS / 2]))
    }

    /// The hidden states of block `n` of the last draft pass, without the anchor's row.
    fn compare_hidden(&mut self, what: &str, n: usize, at: usize, limit: f64) -> Result<()> {
        if !self.lead() {
            return Ok(());
        }
        let (stream, hidden) = (self.stream(), self.runner.dims.hidden);
        let drafter = self.runner.drafter.as_ref().context("no drafter")?;
        let from = DevicePtr::from_buf_offset(drafter.hidden(), (n * DRAFTED + 1) * hidden * 2);
        let got: Vec<u16> = ops_mem::read_device_vec(from, DRAFTS * hidden, stream)?;
        let got: Vec<f32> = got.into_iter().map(f16_to_f32).collect();
        let rows = 0..DRAFTS;
        let want = self
            .wanted
            .floats(&format!("at{at}.final"), std::slice::from_ref(&rows))?;
        self.report.rows(what, &got, &want, hidden, limit);
        Ok(())
    }

    /// `drafts` must follow the reference up to a word that was a close call.
    fn compare_path(&mut self, what: &str, drafts: &Drafts, at: usize) -> Result<()> {
        if !self.lead() {
            return Ok(());
        }
        let rows = 0..DRAFTS;
        let rows = std::slice::from_ref(&rows);
        let margin = self.wanted.floats(&format!("at{at}.margin"), rows)?;
        let share = self.wanted.floats(&format!("at{at}.share"), rows)?;
        let path = self.wanted.bytes(&format!("at{at}.path"), rows)?;
        let path: Vec<i32> = path
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let (drafts, certainty) = (&drafts.words, &drafts.certainty);
        let parts = drafts.iter().zip(&path).position(|(a, b)| a != b);
        let ok = drafts.len() == DRAFTS && parts.is_none_or(|i| margin[i] < CLOSE);
        let line = match parts {
            None => format!("{what}: the same {DRAFTS} words"),
            Some(i) => format!(
                "{what}: word {i} is {}, not {}, with a margin of {:.3}",
                drafts[i], path[i], margin[i]
            ),
        };
        self.report.note(ok, line);
        let same = parts.unwrap_or(DRAFTS);
        let bounds = share.as_chunks::<2>().0.iter();
        let sure = certainty.len() == DRAFTS
            && (certainty.iter().zip(bounds).take(same)).all(|(c, [a, b])| (a..=b).contains(&c));
        self.report
            .note(sure, format!("{what}: certainty {certainty:.3?}"));
        Ok(())
    }

    /// Checks a verify step of `rows` words on the card and on the CPU: both must find the same anchor
    /// and drafts. Returns the model's words.
    fn verify(&mut self, seq: Seq, at: usize, drafts: &[i32], rows: usize) -> Result<Vec<i32>> {
        let (card, stream) = (self.card, self.stream());
        let (sess, comm) = (&card.sess, card.comm.as_ref());
        let mut input = step_input(&self.wanted.tokens, &[(seq, at..at + rows)], self.context);
        input.token_ids[1..1 + drafts.len()].copy_from_slice(drafts);
        self.runner.prepare_step(sess, &input, stream)?;
        self.runner.set_verifying(true);
        self.runner.wait_verified_read(stream)?;
        self.runner
            .forward_prepared(sess, comm, input.forward_dims(), None, stream)?;
        self.runner.set_verifying(false);
        let words = sess.alloc_zeroed(rows * 4, stream)?;
        let out = DeviceMutPtr::from_buf(&words).as_typed_mut_ptr::<i32>();
        self.runner
            .greedy_argmax_prepared(comm, rows as i32, out, stream)?;
        self.runner.record_verify_done(stream)?;
        let ticket = self
            .runner
            .draft_after_verify(sess, comm, Some(&words), 1, rows, stream)?;
        let on_card = ticket.map(|t| t.finish_with_vtoks()).transpose()?;
        card.sync()?;
        let all: Vec<i32> = ops_mem::read_device_vec(DevicePtr::from_buf(&words), rows, stream)?;
        let accepted = 1 + all
            .iter()
            .zip(&input.token_ids[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let anchor = Anchor {
            word: all[accepted - 1],
            position: (at + accepted) as i32,
            slot: seq.slot,
        };
        let on_cpu = self.draft(&[anchor])?;
        if let Some((words, drafts)) = on_card {
            self.report.note(
                words == all && drafts == on_cpu,
                format!(
                    "{accepted} of {rows} words checked at {at} stand, card and CPU draft the same"
                ),
            );
        }
        Ok(all)
    }
}

fn draft_like_the_reference(
    setup: &Setup,
    dir: &std::path::Path,
    wanted: &Reference,
    anchors: &[usize],
    card: &Card<'_>,
) -> Result<Report> {
    let runner = setup.load_with(card, Some(dir))?;
    let context = setup.plan.max_context;
    let mut d = Drafting {
        card,
        wanted,
        runner,
        context,
        report: Report::default(),
    };
    let (sess, comm, stream) = (&card.sess, card.comm.as_ref(), card.sess.compute_stream());
    let second = Seq::new(1, context);

    // The rows a draft pass writes behind its anchor are overwritten by the next chunk.
    let mut fed = 0;
    for &at in anchors {
        d.feed(FIRST, fed..at)?;
        fed = at;
        let drafts = d.draft(&[d.anchor(FIRST, at)])?;
        d.compare_hidden(&format!("drafts at {at}"), 0, at, d.rounding(at)?)?;
        d.compare_path(&format!("drafts at {at}"), &drafts, at)?;
    }
    let last = *anchors.last().context("no anchors")?;
    let alone = d.draft(&[d.anchor(FIRST, last)])?;

    // The same behind the model. The random drafter makes its errors some twenty times larger, so that the
    // drafts only show whether the right hidden states arrived: they stay below 0.51, others would give 1.4.
    let mut read = 0;
    for &at in anchors {
        d.read(second, read..at)?;
        read = at;
        d.draft(&[d.anchor(second, at)])?;
        d.compare_hidden(&format!("drafts behind the model at {at}"), 0, at, 0.7)?;
    }
    let sizes = d
        .runner
        .capture_draft_graphs(sess, comm, &[1, 2], Some(card.barrier), stream)?;
    ensure!(sizes == [1, 2], "captured {sizes:?}");
    let pair = [d.anchor(FIRST, last), d.anchor(second, last)];
    let both = d.draft(&pair)?;
    d.compare_hidden("the first of a captured pair", 0, last, d.rounding(last)?)?;
    if d.lead() {
        let line = format!("a captured pair of drafts at {last}");
        let first = both.of(2, 0).context("drafts for two sequences")?;
        d.compare_path(&line, &first, last)?;
    }

    // Draws: the same seed gives the same path, temperature 0 the best one.
    d.runner.set_gpu_draws(&[seeded(7)], stream)?;
    let drawn = [d.draft(&pair[..1])?, d.draft(&pair[..1])?];
    d.runner.set_gpu_draws(&[seeded(8)], stream)?;
    let other = d.draft(&pair[..1])?;
    d.runner.set_gpu_draws(&[], stream)?;
    let best = d.draft(&pair[..1])?;
    if d.lead() {
        let ok = drawn[0] == drawn[1] && drawn[0] != other && best == alone;
        d.report.note(
            ok,
            format!("draws with one seed {:?}, another {other:?}", drawn[0]),
        );
    }

    // A kept slot brings the drafter's context back.
    if d.runner.num_gdn_prefix_slots() > 0 {
        let kept = d.runner.gdn_prefix_slot_start();
        d.runner.save_gdn_states(&[(FIRST.slot, kept)], stream)?;
        d.feed(FIRST, 0..900)?;
        let spoiled = d.draft(&pair[..1])?;
        d.runner.restore_gdn_states(&[(kept, FIRST.slot)], stream)?;
        let again = d.draft(&pair[..1])?;
        if d.lead() {
            d.report.note(
                again == best && spoiled != best,
                "a restored slot drafts as before".into(),
            );
        }
    }

    // First with drafts that are likely wrong, then with one the model agrees with.
    let guess: Vec<i32> = d.wanted.tokens[..DRAFTS].to_vec();
    let words = d.verify(second, last, &guess, DRAFTED)?;
    d.verify(second, last, &words[..1], DRAFTED)?;
    // A long copy that is refused: its rows may cost the next drafts nothing of their window.
    d.verify(second, last, &words[..1], WIDE)?;
    d.verify(FIRST, last, &guess, WIDE)?;
    let again = d.draft(&pair[..1])?;
    if d.lead() {
        let line = format!("drafts at {last} behind {WIDE} rows that came to nothing");
        d.report.note(again == best, line);
    }

    let graphs = GraphCache::new(sess)?;
    for (key, tokens) in [(1, DRAFTED), (2, 2 * DRAFTED), (3, CHUNK)] {
        let input = step_input(&wanted.tokens, &[(second, 0..tokens)], context);
        d.runner.prepare_step(sess, &input, stream)?;
        card.sync()?;
        graphs.begin_capture(stream)?;
        let scratch = d.runner.buf.scratch();
        let drafter = d.runner.drafter.as_ref().context("no drafter")?;
        drafter.commit(sess, &d.runner.step_io, tokens as i32, scratch, stream)?;
        graphs.end_capture(key, stream)?;
        let ms = time_graph(card, &graphs, key)?;
        card.say(&format!("   context rows of {tokens} tokens: {ms:.3} ms"));
    }
    for n in [1, 2] {
        let started = std::time::Instant::now();
        for _ in 0..50 {
            d.runner
                .draft_from(sess, comm, &pair[..n], None, stream)?
                .map(|t| t.finish())
                .transpose()?;
        }
        ops_mem::stream_sync(stream)?;
        let ms = started.elapsed().as_secs_f64() * 1000.0 / 50.0;
        card.say(&format!("   drafts for {n} sequences: {ms:.3} ms"));
        card.sync()?;
    }
    Ok(d.report)
}

#[test]
#[ignore = "needs GPUs, a packed reference model, its drafter and their references"]
fn drafts_match_the_published_math_gpu() -> Result<()> {
    let setup = Setup::from_env("ONECAT_GLM_PACK", 4096, CHUNK)?;
    let dir = std::env::var("ONECAT_GLM_DRAFTER").context("ONECAT_GLM_DRAFTER not set")?;
    let dir = PathBuf::from(dir);
    let wanted = Reference::open("ONECAT_GLM_DRAFTS")?;
    let anchors = wanted.ints("anchors")?;
    let anchors: Vec<usize> = anchors.iter().map(|&a| a as usize).collect();
    on_every_card(setup.tp, |card| {
        let report = draft_like_the_reference(&setup, &dir, &wanted, &anchors, card)?;
        ensure!(
            report.failures.is_empty(),
            "{} comparisons are out of bounds, the first: {}",
            report.failures.len(),
            report.failures[0]
        );
        Ok(())
    })
}
