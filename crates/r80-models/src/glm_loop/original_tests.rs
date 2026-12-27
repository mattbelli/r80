// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 itself on real cards: texts go through one stage in steps like the server's, and what
// comes out is held against the states of the official model.
//
//   ONECAT_GLM_PACK        rank files of the stage
//   ONECAT_GLM_ORIGINAL    safetensors: `tokens` [texts, words], and `before.N` [texts * words, hidden] in BF16 for
//                          some passes N of the whole model: what the official model hands to that pass. `real`
//                          [texts * words] in U8, if there: 0 for the padding behind short texts, which does not count
//   ONECAT_GLM_STATES_IN   what the stage before left, as this test writes it. The first stage needs none
//   ONECAT_GLM_STATES_SECOND  for a pack that holds a part of the loop's layers as if they were all of them: what its
//                          second cycle gets. No gate then
//   ONECAT_GLM_STATES_OUT  where to write what this stage leaves (FP16, text by text)
//   ONECAT_GLM_STATES_AT   writes what these passes get instead (n,n...): another stage's code can be held against it.
//                          Each has a file of its own, with the pass behind its name if there are several
//   ONECAT_GLM_RESTART     1: goes on with the official model's states wherever they are known, so that every stretch
//                          between them shows by itself what it adds
//   ONECAT_GLM_ROWS        rows of a step, if not half a chunk of 2,048
//   ONECAT_GLM_ERRORS_OUT  where to write the relative error of every row before the last known pass (FP64)

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use r80_ops::DevicePtr;
use r80_ops::mem as ops_mem;
use r80_weights::WeightSource;
use r80_weights::gguf_dequant::{bf16_to_f16, f16_to_f32};

use crate::ModelRunner;

use super::GlmLoopRank;
use super::attention::Shared;
use super::bench::{Card, FIRST, Reference, Setup, on_every_card, row_errors, step_input};
use super::forward::Step;
use super::init::number;
use super::weights::FfnWeights;

/// The server reads a chunk of a prompt in two halves of this many rows.
const HALF: usize = 1024;

/// The rows of words this close to the start keep their context in 8 bits for good.
const START: usize = 64;

/// Rows that lose more than this behind twenty layers of rounded experts come from a mistake.
const MOST: f64 = 0.35;

/// An expert that fewer rows than this took says nothing.
const ENOUGH: usize = 32;

/// Relative errors of all rows before one pass, text by text.
type Depths = BTreeMap<usize, Vec<f64>>;

/// The experts that all rows took in one pass, text by text.
type Routes = BTreeMap<usize, Vec<i32>>;

/// What some passes get, text by text.
type States = BTreeMap<usize, Vec<u16>>;

fn bf16_floats(bytes: &[u8]) -> Vec<f32> {
    let values = bytes.as_chunks::<2>().0;
    values
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect()
}

fn states_from(variable: &str) -> Result<Option<Vec<u16>>> {
    let Some(path) = std::env::var_os(variable) else {
        return Ok(None);
    };
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let values = bytes.as_chunks::<2>().0;
    Ok(Some(
        values.iter().map(|b| u16::from_le_bytes(*b)).collect(),
    ))
}

/// The passes whose input is wanted, if not what the last pass leaves.
fn wanted() -> Result<Option<Vec<usize>>> {
    let list = std::env::var("ONECAT_GLM_STATES_AT").ok();
    list.map(|l| l.split(',').map(str::parse).collect())
        .transpose()
        .context("ONECAT_GLM_STATES_AT")
}

/// Pass `i` gets these rows instead of what the one before has left.
fn start_from(runner: &GlmLoopRank, i: usize, rows: &[u16], step: &Step<'_>) -> Result<()> {
    let (tokens, stream) = (step.dims.num_tokens, step.stream);
    runner.link.set_received(rows, stream)?;
    let residual = &runner.buf.residual;
    runner.link.load(residual, step.comm, tokens, stream)?;
    let layer = &runner.layers[runner.schedule.passes[i].layer];
    runner.norm_residual(layer.attn_norm, &runner.buf.attn_in, step)
}

/// The part of given states that belongs to these rows.
fn rows_of<'a>(states: &'a [u16], rows: &Range<usize>, width: usize) -> Result<&'a [u16]> {
    states
        .get(rows.start * width..rows.end * width)
        .context("the stage before left fewer texts")
}

/// Reads every text in steps of `half` rows and compares before each pass whose states the file has. Returns the
/// experts of the rows and the states that are to be written, too, all on the first rank.
fn read_the_texts(
    setup: &Setup,
    original: &Reference,
    words: usize,
    half: usize,
    card: &Card<'_>,
) -> Result<(Depths, Routes, States)> {
    let mut runner = setup.load(card)?;
    let (stream, comm) = (card.sess.compute_stream(), card.comm.as_ref());
    let (lead, width) = (card.rank == 0, runner.dims.hidden);
    let first_pass = runner.schedule.passes_before;
    let count = runner.schedule.passes.len();
    let handed = states_from("ONECAT_GLM_STATES_IN")?;
    let second = states_from("ONECAT_GLM_STATES_SECOND")?;
    let wanted = wanted()?.unwrap_or_else(|| vec![first_pass + count]);
    let restarts = number("ONECAT_GLM_RESTART")? == Some(1);
    ensure!(
        runner.is_first_stage() || handed.is_some(),
        "a later stage needs ONECAT_GLM_STATES_IN"
    );
    let (mut depths, mut routes, mut left) = (Depths::new(), Routes::new(), States::new());
    let texts = original.tokens.chunks(words).enumerate();
    let steps = texts.flat_map(|(n, tokens)| {
        let halves = (0..words).step_by(half);
        halves.map(move |at| (n * words, tokens, at..words.min(at + half)))
    });
    for (before, tokens, part) in steps {
        let rows = before + part.start..before + part.end;
        if let Some(handed) = &handed {
            let rows = rows_of(handed, &rows, width)?;
            runner.link.set_received(rows, stream)?;
            ops_mem::stream_sync(stream)?;
        }
        let input = step_input(tokens, &[(FIRST, part)], setup.plan.max_context);
        runner.prepare_step(&card.sess, &input, stream)?;
        let step = runner.whole_step(&card.sess, comm, input.forward_dims(), stream);
        runner.open_stage(&step)?;
        let mut shared = Shared::default();
        for i in 0..=count {
            let name = format!("before.{}", first_pass + i);
            let known = original.file.meta(&name).is_some();
            let is_wanted = wanted.contains(&(first_pass + i));
            if lead && (known || is_wanted) {
                let residual = DevicePtr::from_buf(&runner.buf.residual);
                let raw: Vec<u16> = ops_mem::read_device_vec(residual, rows.len() * width, stream)?;
                if known {
                    let got: Vec<f32> = raw.iter().map(|&v| f16_to_f32(v)).collect();
                    let want = original.bytes(&name, std::slice::from_ref(&rows))?;
                    let errors = row_errors(&got, &bf16_floats(&want), width);
                    depths.entry(first_pass + i).or_default().extend(errors);
                }
                if is_wanted {
                    left.entry(first_pass + i).or_default().extend(raw);
                }
            }
            if known && restarts && 0 < i && i < count {
                let states = original.bytes(&name, std::slice::from_ref(&rows))?;
                let states = states.as_chunks::<2>().0.iter();
                let states: Vec<u16> = states
                    .map(|b| bf16_to_f16(u16::from_le_bytes(*b)))
                    .collect();
                start_from(&runner, i, &states, &step)?;
                ops_mem::stream_sync(stream)?;
            }
            let pass = runner.schedule.passes.get(i).copied();
            let begins_again = pass.is_some_and(|p| p.opens_cycle && p.cycle > 0);
            if let Some(second) = second.as_ref().filter(|_| begins_again) {
                start_from(&runner, i, rows_of(second, &rows, width)?, &step)?;
                ops_mem::stream_sync(stream)?;
            }
            if let Some(pass) = pass {
                runner.attention_block(i, &mut shared, &step)?;
                runner.ffn_block(i, &step)?;
                let ffn = &runner.layers[pass.layer].ffn;
                if lead && matches!(ffn, FfnWeights::Moe(_)) {
                    let ids = runner.buf.read(runner.buf.ffn.ids);
                    let ids: Vec<i32> =
                        ops_mem::read_device_vec(ids, rows.len() * runner.dims.top_k, stream)?;
                    routes.entry(first_pass + i).or_default().extend(ids);
                }
                if pass.closes_cycle && second.is_none() {
                    runner.close_cycle(i, &step)?;
                }
            }
        }
        card.sync()?;
    }
    Ok((depths, routes, left))
}

/// The rows that hold words, text by text: a short text ends in padding.
fn rows_with_words(original: &Reference, words: usize) -> Result<Vec<Vec<usize>>> {
    let rows = original.tokens.len();
    let real = match original.file.meta("real") {
        Some(_) => original.bytes("real", std::slice::from_ref(&(0..rows)))?,
        None => vec![1; rows],
    };
    let of_text = |first: usize| {
        (first..first + words)
            .filter(|&row| real[row] != 0)
            .collect()
    };
    Ok((0..rows).step_by(words).map(of_text).collect())
}

/// The error at `share` percent of the rows.
fn at(errors: &mut [f64], share: usize) -> f64 {
    errors.sort_by(f64::total_cmp);
    errors
        .get(errors.len().saturating_sub(1) * share / 100)
        .copied()
        .unwrap_or(f64::NAN)
}

/// Two lines per depth, the second one text by text. Returns what is out of bounds.
fn tell(depths: &Depths, texts: &[Vec<usize>]) -> Vec<String> {
    let mut wrong = Vec::new();
    for (pass, errors) in depths {
        let of = |rows: &[usize]| rows.iter().map(|&row| errors[row]).collect::<Vec<f64>>();
        let mut all = of(&texts.concat());
        let starts: Vec<&[usize]> = texts.iter().map(|t| &t[..START.min(t.len())]).collect();
        let mut starts = of(&starts.concat());
        let middles: Vec<String> = texts
            .iter()
            .map(|t| format!("{:.2}", 100.0 * at(&mut of(t), 50)))
            .collect();
        let line = format!(
            "before pass {pass}: rows are off by {:.2} % in the middle, 90 % by less than {:.2}, 99 % by less than \
             {:.2}, the worst by {:.2}; the first {START} words of a text by {:.2}",
            100.0 * at(&mut all, 50),
            100.0 * at(&mut all, 90),
            100.0 * at(&mut all, 99),
            100.0 * at(&mut all, 100),
            100.0 * at(&mut starts, 50),
        );
        println!("   {line}");
        println!("      text by text: {}", middles.join(" "));
        // Not a number is no small error.
        if at(&mut all, 50).is_nan() || at(&mut all, 50) > MOST {
            wrong.push(line);
        }
    }
    wrong
}

/// One bad expert among 256 does not show in the middle of all rows, only in those that took it. So for every expert
/// of the passes since the last known states: how far are its rows off, compared with the others of their text?
fn tell_by_expert(errors: &[f64], routes: &[(&usize, &Vec<i32>)], texts: &[Vec<usize>]) {
    let mut against_text = BTreeMap::new();
    for rows in texts {
        let mut of_text: Vec<f64> = rows.iter().map(|&row| errors[row]).collect();
        let middle = at(&mut of_text, 50);
        against_text.extend(rows.iter().map(|&row| (row, (errors[row] / middle).ln())));
    }
    let mut order: Vec<usize> = against_text.keys().copied().collect();
    order.sort_by(|a, b| against_text[b].total_cmp(&against_text[a]));
    let worst: BTreeSet<usize> = order.iter().copied().take(order.len() / 1000).collect();
    // For every expert its rows, the sum of their errors, and how many of them are among the worst.
    let mut experts: BTreeMap<(usize, i32), (usize, f64, usize)> = BTreeMap::new();
    for &(&pass, ids) in routes {
        let top_k = ids.len() / errors.len().max(1);
        for (&row, off) in &against_text {
            let ids = &ids[row * top_k..(row + 1) * top_k];
            for &id in ids {
                let e = experts.entry((pass, id)).or_default();
                *e = (e.0 + 1, e.1 + off, e.2 + usize::from(worst.contains(&row)));
            }
        }
    }
    let seen = experts.len();
    let mut known: Vec<_> = experts
        .into_iter()
        .filter(|(_, (rows, ..))| *rows >= ENOUGH)
        .map(|((pass, id), (rows, sum, bad))| ((sum / rows as f64).exp(), pass, id, rows, bad))
        .collect();
    known.sort_by(|a, b| b.0.total_cmp(&a.0));
    let Some(middle) = known.get(known.len() / 2) else {
        return;
    };
    println!(
        "   {seen} experts took rows, {} of them at least {ENOUGH}. Error of an expert's rows over the middle of their \
         text: {:.2} for the middle expert; the highest:",
        known.len(),
        middle.0
    );
    let line = |(ratio, pass, id, rows, bad): &(f64, usize, i32, usize, usize)| {
        println!(
            "      {ratio:.2} pass {pass} expert {id}: {rows} rows, {bad} of the {} worst",
            worst.len()
        );
    };
    known.iter().take(8).for_each(line);
    known.sort_by_key(|e| std::cmp::Reverse(e.4));
    println!(
        "   and the experts that the {} worst rows share most:",
        worst.len()
    );
    known.iter().take(5).for_each(line);
}

#[test]
#[ignore = "needs GPUs, a packed stage and the states of the official model"]
fn texts_match_the_original_gpu() -> Result<()> {
    let original = Reference::open("ONECAT_GLM_ORIGINAL")?;
    let shape = original.file.meta("tokens").map(|m| m.shape.clone());
    let words = *shape
        .as_deref()
        .and_then(<[usize]>::last)
        .context("no `tokens`")?;
    // A piece is as long as half a chunk.
    let half = number("ONECAT_GLM_ROWS")?.unwrap_or(HALF).min(words);
    let setup = Setup::from_env("ONECAT_GLM_PACK", 2 * words, words.max(2 * half))?;
    on_every_card(setup.tp, |card| {
        let (depths, routes, left) = read_the_texts(&setup, &original, words, half, card)?;
        if card.rank > 0 {
            return Ok(());
        }
        if let Ok(path) = std::env::var("ONECAT_GLM_STATES_OUT") {
            for (pass, states) in &left {
                let bytes: Vec<u8> = states.iter().flat_map(|v| v.to_le_bytes()).collect();
                let path = match left.len() {
                    1 => path.clone(),
                    _ => format!("{path}.{pass}"),
                };
                std::fs::write(&path, bytes)?;
                let rows = states.len() / setup.model.hidden_size;
                println!("   {rows} rows before pass {pass} written");
            }
        }
        let texts = rows_with_words(&original, words)?;
        let wrong = tell(&depths, &texts);
        let mut since = 0;
        for (&pass, errors) in &depths {
            let between: Vec<_> = routes.range(since..pass).collect();
            tell_by_expert(errors, &between, &texts);
            since = pass;
        }
        if let Some((_, errors)) = depths.last_key_value()
            && let Some(path) = std::env::var_os("ONECAT_GLM_ERRORS_OUT")
        {
            let bytes: Vec<u8> = errors.iter().flat_map(|e| e.to_le_bytes()).collect();
            std::fs::write(&path, bytes)?;
        }
        ensure!(wrong.is_empty(), "far from the original: {}", wrong[0]);
        Ok(())
    })
}
