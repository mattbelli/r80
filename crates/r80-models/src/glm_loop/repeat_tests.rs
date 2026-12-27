// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Whether the same step of GLM-5.4 leaves the same bits every time and on every card of a stage.
//
// Two texts take turns in the same place, so whatever reads too early finds the other one. What a step leaves is
// compared pass by pass and row by row: a pass makes its context rows from its input alone. So the first pass with other
// rows tells where a step went another way, and if one card is alone with them, on which card.
//
//   ONECAT_GLM_PACK          rank files of one stage
//   ONECAT_GLM_STATES_IN     what the stage before left of real texts (FP16), if there is one
//   ONECAT_GLM_CARD_CONTEXT  tokens of context on the card: the last way has its rows in CPU RAM
//   ONECAT_GLM_WAYS          only the ways with these numbers, as in 0,3
//   ONECAT_GLM_RUNS          runs of each way instead of its own number
//   ONECAT_GLM_TIMES         if set, the same model also tells how long steps of 128 to 1,000 rows take in halves

use std::hash::{DefaultHasher, Hasher};
use std::sync::Arc;

use anyhow::{Context, Result};
use r80_ops::mem as ops_mem;
use r80_ops::{DevicePtr, OnecatStream};

use crate::ModelRunner;

use super::GlmLoopRank;
use super::bench::{BLOCK, Card, FIRST, Setup, step_input};
use super::init::number;
use super::operator_times::{real_rows, time_split_steps};

/// How a step runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum How {
    AsInTheServer,
    MatricesInFp16,
    InOnePiece,
    SearchesOnEveryCard,
    SumsInFp16,
    SumsByKernels,
    RowsInRam,
}

const WAYS: [(How, &str, usize, usize); 11] = [
    (How::AsInTheServer, "as in the server", 2048, 30),
    (How::AsInTheServer, "as in the server", 1344, 30),
    (How::AsInTheServer, "as in the server", 200, 40),
    (How::AsInTheServer, "as in the server", 100, 40),
    (How::AsInTheServer, "as in the server", 16, 60),
    (How::MatricesInFp16, "all matrices in FP16", 1344, 30),
    (How::InOnePiece, "in one piece", 1024, 30),
    (How::SearchesOnEveryCard, "searches not shared", 1344, 30),
    (How::SumsInFp16, "sums in FP16", 1344, 20),
    (How::SumsByKernels, "sums by kernels", 1344, 20),
    (How::RowsInRam, "context in CPU RAM", 1344, 30),
];

/// A number for every row that a pass wrote, and for those of the residual stream behind the last one.
type Prints = Vec<Vec<u64>>;

/// Where a pass has written its rows: first row in the bank, rows per position.
fn written(runner: &GlmLoopRank, pass: usize, first_block: usize) -> (usize, usize) {
    let (cache, pass) = (&runner.cache, &runner.schedule.passes[pass]);
    if pass.has_window() {
        return (cache.plan.ring, 2);
    }
    let row = first_block * BLOCK;
    let tiers = cache.tiers.as_ref().map(|t| t.plan);
    let far = tiers.and_then(|plan| Some(plan.ram + row.checked_sub(plan.card_rows)?));
    (far.unwrap_or(row), 1)
}

fn prints(
    runner: &GlmLoopRank,
    first_block: usize,
    rows: usize,
    stream: OnecatStream,
) -> Result<Prints> {
    let mut all = Vec::new();
    let finish = |hashers: Vec<DefaultHasher>| hashers.iter().map(Hasher::finish).collect();
    for (i, pass) in runner.schedule.passes.iter().enumerate() {
        let (first, width) = written(runner, i, first_block);
        let mut hashers = vec![DefaultHasher::new(); rows];
        for (buffer, bytes) in runner.cache.rows[pass.layer].arrays() {
            let from = DevicePtr::from_buf_offset(buffer, first * bytes);
            let left: Vec<u8> = ops_mem::read_device_vec(from, rows * width * bytes, stream)?;
            for (hasher, row) in hashers.iter_mut().zip(left.chunks_exact(width * bytes)) {
                hasher.write(row);
            }
        }
        all.push(finish(hashers));
    }
    let bytes = runner.dims.hidden * 2;
    let residual = DevicePtr::from_buf(&runner.buf.residual);
    let left: Vec<u8> = ops_mem::read_device_vec(residual, rows * bytes, stream)?;
    let mut hashers = vec![DefaultHasher::new(); rows];
    for (hasher, row) in hashers.iter_mut().zip(left.chunks_exact(bytes)) {
        hasher.write(row);
    }
    all.push(finish(hashers));
    Ok(all)
}

/// What most cards have.
fn most(cards: &[u64]) -> u64 {
    let count = |v: &u64| cards.iter().filter(|w| *w == v).count();
    let best = cards.iter().rev().max_by_key(|v| count(v));
    best.copied().unwrap_or(0)
}

/// Rows of a pass that a card has for itself, or that all have unlike the first time.
#[derive(Default)]
struct Others {
    pass: usize,
    /// `None`: all cards together.
    card: Option<usize>,
    rows: Vec<usize>,
}

/// The first pass with rows of which one card has its own version, and the first one where most cards have others than
/// `before`.
fn others(cards: &[Arc<Prints>], before: &Prints) -> [Option<Others>; 2] {
    let (mut alone, mut together): (Option<Others>, Option<Others>) = (None, None);
    for pass in 0..before.len() {
        for row in 0..before[pass].len() {
            let here: Vec<u64> = cards.iter().map(|c| c[pass][row]).collect();
            let usual = most(&here);
            if let Some(card) = here.iter().position(|&v| v != usual) {
                let first = alone.get_or_insert_with(|| Others {
                    pass,
                    card: Some(card),
                    ..Others::default()
                });
                if first.pass == pass && first.card == Some(card) {
                    first.rows.push(row);
                }
            }
            if usual != before[pass][row] {
                let first = together.get_or_insert_with(|| Others {
                    pass,
                    ..Others::default()
                });
                if first.pass == pass {
                    first.rows.push(row);
                }
            }
        }
    }
    [alone, together]
}

/// How far a row of one card is from that of another: 4-bit values that differ and by how much, scales.
fn distance(ours: &[Vec<u8>], theirs: &[Vec<u8>]) -> String {
    let nibbles = |row: &[u8]| -> Vec<i32> {
        row.iter()
            .flat_map(|&b| [i32::from(b & 15), i32::from(b >> 4)])
            .collect()
    };
    let (a, b) = (nibbles(&ours[0]), nibbles(&theirs[0]));
    let off = |a: &[i32], b: &[i32]| {
        let differ: Vec<i32> = a.iter().zip(b).map(|(a, b)| (a - b).abs()).collect();
        let count = differ.iter().filter(|&&d| d > 0).count();
        (count, a.len(), differ.into_iter().max().unwrap_or(0))
    };
    let bytes = |row: &[u8]| -> Vec<i32> { row.iter().map(|&b| i32::from(b as i8)).collect() };
    let scales = |row: &[u8]| -> Vec<f32> {
        let values = row.as_chunks::<4>().0;
        values.iter().map(|b| f32::from_le_bytes(*b)).collect()
    };
    format!(
        "latent (others, of, most) {:?}, rotary {:?}, scales {:?} instead of {:?}",
        off(&a, &b),
        off(&bytes(&ours[1]), &bytes(&theirs[1])),
        scales(&ours[2]),
        scales(&theirs[2])
    )
}

fn row_of(
    runner: &GlmLoopRank,
    (pass, first_block, row): (usize, usize, usize),
    stream: OnecatStream,
) -> Result<Vec<Vec<u8>>> {
    let (first, width) = written(runner, pass, first_block);
    let bank = &runner.cache.rows[runner.schedule.passes[pass].layer];
    let arrays = bank.arrays().into_iter().map(|(buffer, bytes)| {
        let from = DevicePtr::from_buf_offset(buffer, (first + row * width) * bytes);
        ops_mem::read_device_vec(from, width * bytes, stream)
    });
    arrays.collect()
}

fn name_of(runner: &GlmLoopRank, pass: usize) -> String {
    match runner.schedule.passes.get(pass) {
        Some(p) => format!(
            "pass {pass} (layer {}, cycle {}{})",
            runner.first_layer + p.layer,
            p.cycle,
            if p.searches { ", with search" } else { "" }
        ),
        None => "the residual stream at the end".to_owned(),
    }
}

fn runs_of(rows: &[usize]) -> String {
    let parts = rows.chunk_by(|a, b| a + 1 == *b);
    let parts: Vec<String> = parts
        .map(|r| format!("{}-{}", r[0], r[r.len() - 1]))
        .collect();
    let shown = parts.len().min(6);
    format!(
        "{} rows: {}{}",
        rows.len(),
        parts[..shown].join(" "),
        if shown < parts.len() { " ..." } else { "" }
    )
}

struct Steps<'a> {
    card: &'a Card<'a>,
    /// For stages behind the first one.
    path: Option<&'a str>,
    /// Two texts.
    words: [Vec<i32>; 2],
    context: usize,
}

impl Steps<'_> {
    /// Reads `rows` rows of a text into the blocks from `first_block` on. Like in the server only the first card has
    /// them and gives them to the others, which still hold those of another text.
    fn read(
        &self,
        runner: &mut GlmLoopRank,
        text: usize,
        rows: usize,
        first_block: usize,
    ) -> Result<()> {
        let (card, stream) = (self.card, self.card.sess.compute_stream());
        if !runner.is_first_stage() {
            let path = self.path.context("ONECAT_GLM_STATES_IN not set")?;
            let from = if card.rank == 0 { text } else { 7 };
            let received = real_rows(path, from * 2048, rows, runner.dims.hidden)?;
            runner.link.set_received(&received, stream)?;
            let comm = card.comm.as_ref();
            runner.link.broadcast_received(comm, rows as i32, stream)?;
        }
        let mut input = step_input(&self.words[text], &[(FIRST, 0..rows)], self.context);
        input.block_table = (0..input.max_blocks_per_seq)
            .map(|b| first_block as i32 + b)
            .collect();
        let (dims, last) = (input.forward_dims(), [rows as i32 - 1]);
        runner.prepare_step(&card.sess, &input, stream)?;
        runner.forward_prepared(&card.sess, card.comm.as_ref(), dims, Some(&last), stream)?;
        ops_mem::stream_sync(stream)
    }

    /// Everybody's version of something.
    fn meet<T: Clone + Send + 'static>(&self, mine: T) -> Result<Vec<T>> {
        let seat = self.card.seat.as_ref();
        seat.map_or_else(|| Ok(vec![mine.clone()]), |seat| seat.meet(mine.clone()))
    }

    fn compare(
        &self,
        runner: &mut GlmLoopRank,
        (name, rows, runs): (&str, usize, usize),
        first_block: usize,
    ) -> Result<()> {
        let stream = self.card.sess.compute_stream();
        let mut before: Vec<Prints> = Vec::new();
        let (mut alone_on, mut changed) = (
            vec![0usize; self.card.seat.as_ref().map_or(1, |s| s.cards())],
            0,
        );
        for run in 0..runs {
            let text = run % 2;
            self.read(runner, text, rows, first_block)?;
            let all = self.meet(Arc::new(prints(runner, first_block, rows, stream)?))?;
            if before.len() <= text {
                let usual = |pass: usize| {
                    let row = |row| most(&all.iter().map(|c| c[pass][row]).collect::<Vec<_>>());
                    (0..rows).map(row).collect()
                };
                before.push((0..all[0].len()).map(usual).collect());
            }
            let [alone, together] = others(&all, &before[text]);
            changed += usize::from(alone.is_some() || together.is_some());
            if let Some(first) = &alone
                && let Some(card) = first.card
            {
                alone_on[card] += 1;
                let mut line = format!(
                    "  run {run}: card {card} is alone at {}, {}",
                    name_of(runner, first.pass),
                    runs_of(&first.rows)
                );
                if first.pass < runner.schedule.passes.len() {
                    let at = (first.pass, first_block, first.rows[0]);
                    let versions = self.meet(row_of(runner, at, stream)?)?;
                    let other = &versions[(card + 1) % versions.len()];
                    line += &format!("; row {}: {}", at.2, distance(&versions[card], other));
                }
                self.card.say(&line);
            }
            if let Some(first) = &together {
                self.card.say(&format!(
                    "  run {run}: all cards have others than before at {}, {}",
                    name_of(runner, first.pass),
                    runs_of(&first.rows)
                ));
            }
        }
        self.card.say(&format!(
            "{name}, {rows} rows: {changed} of {runs} runs differ; first differences on cards {alone_on:?}"
        ));
        Ok(())
    }
}

#[test]
#[ignore = "needs GPUs, a packed stage and what the stage before left of real texts"]
fn the_same_rows_leave_the_same_bits_gpu() -> Result<()> {
    let path = std::env::var("ONECAT_GLM_STATES_IN").ok();
    let runs: Option<usize> = number("ONECAT_GLM_RUNS")?;
    let ways = std::env::var("ONECAT_GLM_WAYS").ok();
    let ways: Option<Vec<usize>> =
        ways.map(|list| list.split(',').filter_map(|n| n.parse().ok()).collect());
    let setup = Setup::from_env("ONECAT_GLM_PACK", 32_768, 2048)?;
    setup.on_cards(|card| {
        let mut runner = setup.load(card)?;
        let steps = Steps {
            card,
            path: path.as_deref(),
            words: [7, 7_007].map(|first| (0..997).map(|i| i * 131 + first).collect()),
            context: 8_192,
        };
        let on_card = runner.cache.blocks_on_card();
        card.say(&format!(
            "{on_card} of {} blocks on the card, whole numbers: {}",
            runner.cache.usable_blocks,
            runner.whole_numbers.is_some()
        ));
        for (i, &(how, name, rows, own)) in WAYS.iter().enumerate() {
            let in_ram = how == How::RowsInRam;
            let wanted = ways.as_ref().is_none_or(|ways| ways.contains(&i));
            if !wanted || (in_ram && on_card + 512 > runner.cache.usable_blocks) {
                continue;
            }
            let usual = (
                runner.whole_rows,
                runner.share_searches,
                runner.sums_in_8_bits,
                runner.rows_per_sum,
            );
            let mut room = None;
            match how {
                How::AsInTheServer | How::RowsInRam => {}
                How::MatricesInFp16 => room = runner.whole_numbers.take(),
                How::InOnePiece => runner.whole_rows = usize::MAX,
                How::SearchesOnEveryCard => runner.share_searches = Some(false),
                How::SumsInFp16 => runner.sums_in_8_bits = false,
                How::SumsByKernels => runner.rows_per_sum = 126,
            }
            let first_block = if in_ram { on_card } else { 0 };
            steps.compare(&mut runner, (name, rows, runs.unwrap_or(own)), first_block)?;
            if room.is_some() {
                runner.whole_numbers = room;
            }
            (
                runner.whole_rows,
                runner.share_searches,
                runner.sums_in_8_bits,
                runner.rows_per_sum,
            ) = usual;
        }
        match (&path, std::env::var_os("ONECAT_GLM_TIMES")) {
            (Some(path), Some(_)) => time_split_steps(card, &mut runner, path, 16_384),
            _ => Ok(()),
        }
    })
}
