// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — How long each operator of a GLM-5.4 layer takes on one card of a stage, from graphs
// that run it many times in a row. And how long every block, whole rounds and whole prompt chunks take
// with all sums over the cards.
//
//   ONECAT_GLM_PACK      rank files of one stage
//   ONECAT_GLM_EXPERTS   rank files that hold a layer with all 256 experts
//   ONECAT_GLM_DRAFTER   rank files of the drafter, for the memory of a server
//   ONECAT_GLM_SOLO      if set, one card takes the first rank's share and works alone
//   ONECAT_GLM_STATES_IN what the stage before left of real texts, instead of made-up rows for prompt chunks

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use r80_ops::mem as ops_mem;
use r80_ops::{DeviceMutPtr, DevicePtr, GraphCache, OnecatDtype, OnecatStream, device_query};
use r80_weights::gguf_dequant::f32_to_f16;

use crate::ModelRunner;
use crate::blocks::fitq_experts::{bind_fitq_layer, run_fitq_experts};

use super::GlmLoopRank;
use super::attention::Shared;
use super::bench::{
    BLOCK, Card, DRAFTED, FIRST, Setup, WIDE, on_every_card, step_input, time_graph, use_picks,
};
use super::forward::Step;
use super::init::number;
use super::reference_tests::capture;
use super::schedule::Pass;
use super::weights::FfnWeights;

/// Runs of an operator per graph.
const REPEATS: usize = 16;
/// Larger steps take so long that launching them without a graph costs nothing beside it.
const GRAPH_TOKENS: i32 = 64;
const CONTEXT: usize = 30_000;

struct Bench<'a> {
    card: &'a Card<'a>,
    runner: &'a GlmLoopRank,
    step: Step<'a>,
    graphs: GraphCache,
    key: Cell<u64>,
    sum: Cell<f64>,
}

impl Bench<'_> {
    fn time(&self, name: &str, work: impl Fn() -> Result<()>) -> Result<f64> {
        let stream = self.step.stream;
        work()?;
        self.card.sync()?;
        let ms = if self.step.dims.num_tokens <= GRAPH_TOKENS {
            self.key.set(self.key.get() + 1);
            self.graphs.begin_capture(stream)?;
            for _ in 0..REPEATS {
                work()?;
            }
            self.graphs.end_capture(self.key.get(), stream)?;
            time_graph(self.card, &self.graphs, self.key.get())? / REPEATS as f64
        } else {
            let mut best = f64::MAX;
            for _ in 0..4 {
                self.card.sync()?;
                let started = Instant::now();
                work()?;
                ops_mem::stream_sync(stream)?;
                best = best.min(started.elapsed().as_secs_f64() * 1000.0);
            }
            best
        };
        self.card.say(&format!("  {ms:8.4} ms  {name}"));
        Ok(ms)
    }

    /// An operator that every pass runs once.
    fn add(&self, name: &str, work: impl Fn() -> Result<()>) -> Result<()> {
        self.sum.set(self.sum.get() + self.time(name, work)?);
        Ok(())
    }

    /// Everything a pass does on its own card, in order. What an operator reads, those before it left.
    fn pass(&self, pass: &Pass) -> Result<()> {
        let (r, step) = (self.runner, &self.step);
        let (b, d, layer) = (&r.buf, &r.dims, &r.layers[pass.layer]);
        let parts = &b.attention;
        let input = DevicePtr::from_buf(&b.attn_in);

        self.add("keys, values and small queries", || {
            r.project_input(layer, None, input, step)
        })?;
        self.add("rows into the cache", || r.write_rows(pass, layer, step))?;
        self.add("norm of the queries", || r.norm_queries(layer, step))?;
        self.add("queries", || r.project_queries(layer, None, step))?;
        if pass.searches
            && let (Some(index), Some(keys)) = (&layer.index, &r.cache.index[pass.layer])
        {
            self.time("keys, values and small queries with an index", || {
                r.project_input(layer, Some(index), input, step)
            })?;
            self.time("queries with an index", || {
                r.project_queries(layer, Some(index), step)
            })?;
            self.time("index: norm, rotation, key into the cache", || {
                r.prepare_index(index, keys, step)
            })?;
            self.time("index: first search of a step", || {
                r.search_index(pass, keys, step, &mut false)
            })?;
            self.time("index: every other search", || {
                r.search_index(pass, keys, step, &mut true)
            })?;
            self.time("index: rows behind the picks", || r.find_rows(pass, step))?;
        }
        let heads = parts.heads[step.half];
        let queries = (layer.key_fold, heads, parts.q_folded);
        let values = (layer.value_unfold, parts.latent, heads);
        self.add("queries into the latent space", || {
            r.per_head(layer, queries, (d.key, d.latent, d.rope), step)
        })?;
        self.add("attention", || r.attend(pass, layer.heads, step))?;
        self.add("values out of the latent space", || {
            r.per_head(layer, values, (d.latent, d.value, 0), step)
        })?;
        let out = DeviceMutPtr::from_buf(&b.ffn_in);
        self.add("output matrix", || r.project_output(layer, out, step))?;
        match &layer.ffn {
            FfnWeights::Dense(_) => {
                self.add("dense feed-forward", || {
                    r.feed_forward(layer, input, out, step)
                })?;
            }
            FfnWeights::Moe(moe) => {
                self.add("router and shared expert, first half", || {
                    r.score_experts(moe, input, step)
                })?;
                self.add("choice of the experts", || r.pick_experts(moe, step))?;
                self.add("experts", || r.routed_experts(moe, input, out, None, step))?;
                self.add("shared expert, second half", || {
                    r.add_shared_expert(moe, out, step)
                })?;
            }
        }
        self.add("two norms", || {
            r.norm_residual(layer.attn_norm, &b.ffn_in, step)?;
            r.norm_residual(layer.ffn_norm, &b.ffn_in, step)
        })
    }
}

#[test]
#[ignore = "needs GPUs and a packed model"]
fn time_of_every_operator_gpu() -> Result<()> {
    let setup = Setup::from_env("ONECAT_GLM_PACK", 32_768, 2048)?;
    let context = setup.plan.max_context;
    let words: Vec<i32> = (0..997).map(|i| i * 131 + 7).collect();
    setup.on_cards(|card| {
        let mut runner = setup.load(card)?;
        let stream = card.sess.compute_stream();
        for tokens in [1, 4, DRAFTED, 2 * DRAFTED, WIDE, runner.buf.piece_rows] {
            let parts = [(FIRST, CONTEXT - tokens..CONTEXT)];
            let input = step_input(&words, &parts, context);
            runner.prepare_step(&card.sess, &input, stream)?;
            let passes = runner.schedule.passes.clone();
            let step = runner.whole_step(&card.sess, None, input.forward_dims(), stream);
            if runner.is_first_stage() {
                runner.open_stage(&step)?;
            }
            let bench = Bench {
                card,
                runner: &runner,
                step,
                graphs: GraphCache::new(&card.sess)?,
                key: Cell::new(0),
                sum: Cell::new(0.0),
            };
            let expert = |p: &&Pass| matches!(runner.layers[p.layer].ffn, FfnWeights::Moe(_));
            let searching = passes.iter().filter(expert).find(|p| p.searches);
            let pass = searching.or(passes.first()).context("no pass")?;
            let heads = runner.layers[pass.layer].heads;
            card.say(&format!(
                "{tokens} tokens behind {CONTEXT}, layer {} with {heads} heads:",
                pass.layer
            ));
            bench.pass(pass)?;
            card.say(&format!(
                "  {:8.4} ms  a pass without search and sums over cards",
                bench.sum.get()
            ));
            if let Some(later) = passes.iter().find(|p| p.cycle > 0) {
                let heads = runner.layers[later.layer].heads;
                runner.find_rows(later, &bench.step)?;
                bench.time(&format!("attention with the window, {heads} heads"), || {
                    runner.attend(later, heads, &bench.step)
                })?;
            }
            card.sync()?;
        }
        Ok(())
    })
}

/// Stands in for the stage before. The rows all differ, as those of a text do: rows that are alike pick the same few
/// experts, and then a chunk looks a tenth faster than it is.
fn receive_rows(runner: &GlmLoopRank, tokens: usize, stream: OnecatStream) -> Result<()> {
    if runner.is_first_stage() {
        return Ok(());
    }
    let rows: Vec<u16> = match std::env::var("ONECAT_GLM_STATES_IN") {
        Ok(path) => real_rows(&path, 0, tokens, runner.dims.hidden)?,
        Err(_) => (0..tokens * runner.dims.hidden)
            .map(|i| f32_to_f16(((i * 7919) % 2003) as f32 / 1000.0 - 1.0))
            .collect(),
    };
    runner.link.set_received(&rows, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(())
}

/// One card alone cannot tell this: chunks in halves hide the sums over the cards only as far as the links are fast enough.
#[test]
#[ignore = "needs GPUs and a packed model"]
fn time_of_prompt_chunks_gpu() -> Result<()> {
    let tokens: usize = number("ONECAT_GLM_CHUNK")?.unwrap_or(2048);
    let setup = Setup::from_env("ONECAT_GLM_PACK", 131_072, tokens)?;
    let context = setup.plan.max_context;
    let words: Vec<i32> = (0..997).map(|i| i * 131 + 7).collect();
    setup.on_cards(|card| {
        let mut runner = setup.load(card)?;
        let (comm, stream) = (card.comm.as_ref(), card.sess.compute_stream());
        let passes = runner.schedule.passes.len();
        receive_rows(&runner, tokens, stream)?;
        for at in [3_000, 30_000, 120_000] {
            let input = step_input(&words, &[(FIRST, at..at + tokens)], context);
            let (dims, last) = (input.forward_dims(), [tokens as i32 - 1]);
            runner.prepare_step(&card.sess, &input, stream)?;
            let mut times = Vec::new();
            for _ in 0..8 {
                card.sync()?;
                let started = Instant::now();
                runner.forward_prepared(&card.sess, comm, dims, Some(&last), stream)?;
                ops_mem::stream_sync(stream)?;
                times.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(f64::total_cmp);
            card.say(&format!(
                "chunk of {tokens} tokens behind {at}: best {:.2} ms, middle {:.2} ms, {:.3} ms per pass",
                times[0],
                times[times.len() / 2],
                times[0] / passes as f64
            ));
        }
        Ok(())
    })
}

/// Part of what the stage before left of real texts (ONECAT_GLM_STATES_IN, FP16), as rows of one long prompt.
pub(super) fn real_rows(path: &str, first: usize, count: usize, width: usize) -> Result<Vec<u16>> {
    let mut file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
    file.seek(SeekFrom::Start((first * width * 2) as u64))?;
    let mut bytes = vec![0u8; count * width * 2];
    file.read_exact(&mut bytes)?;
    let values = bytes.as_chunks::<2>().0;
    Ok(values.iter().map(|b| u16::from_le_bytes(*b)).collect())
}

/// How the rows of a step spread over the experts: experts that took any, the most that one took, and the tiles of 64
/// rows that the kernel makes of them. A tile reads the whole expert.
fn spread(ids: &[i32]) -> (usize, usize, usize) {
    let mut rows: HashMap<i32, usize> = HashMap::new();
    for &id in ids {
        *rows.entry(id).or_default() += 1;
    }
    let tiles = rows.values().map(|n| n.div_ceil(64)).sum();
    (rows.len(), rows.values().copied().max().unwrap_or(0), tiles)
}

/// The last stage's part of reading a prompt as long as all texts of ONECAT_GLM_STATES_IN together, chunk by chunk like
/// the server. Made-up rows spread evenly over the experts, those of a text do not.
#[test]
#[ignore = "needs GPUs, a packed stage and what the stage before left of real texts"]
fn time_of_a_real_prompt_gpu() -> Result<()> {
    let path = std::env::var("ONECAT_GLM_STATES_IN").context("ONECAT_GLM_STATES_IN not set")?;
    let tokens: usize = number("ONECAT_GLM_CHUNK")?.unwrap_or(2048);
    let setup = Setup::from_env("ONECAT_GLM_PACK", 131_072, tokens)?;
    let context = setup.plan.max_context;
    let words: Vec<i32> = (0..997).map(|i| i * 131 + 7).collect();
    setup.on_cards(|card| {
        let mut runner = setup.load(card)?;
        let (comm, stream, width) = (
            card.comm.as_ref(),
            card.sess.compute_stream(),
            runner.dims.hidden,
        );
        let chunks = std::fs::metadata(&path)?.len() as usize / (tokens * width * 2);
        let mut times = Vec::new();
        for n in 0..chunks {
            let part = n * tokens..(n + 1) * tokens;
            let rows = real_rows(&path, part.start, tokens, width)?;
            runner.link.set_received(&rows, stream)?;
            let input = step_input(&words, &[(FIRST, part)], context);
            let (dims, last) = (input.forward_dims(), [tokens as i32 - 1]);
            runner.prepare_step(&card.sess, &input, stream)?;
            card.sync()?;
            let started = Instant::now();
            runner.forward_prepared(&card.sess, comm, dims, Some(&last), stream)?;
            ops_mem::stream_sync(stream)?;
            times.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        let line: Vec<String> = times.iter().map(|ms| format!("{ms:.0}")).collect();
        let all: f64 = times.iter().sum();
        card.say(&format!(
            "chunks of {tokens} real tokens: {} ms, {:.1} on average, {:.0} tokens per second",
            line.join(" "),
            all / chunks as f64,
            (chunks * tokens) as f64 / all * 1000.0
        ));
        Ok(())
    })
}

/// Steps of a few hundred rows of the same texts behind 8,192 others: in one piece, with attention in halves, and all in
/// halves. How the rows are split must not change what comes out.
#[test]
#[ignore = "needs GPUs, a packed stage and what the stage before left of real texts"]
fn time_of_split_steps_gpu() -> Result<()> {
    let path = std::env::var("ONECAT_GLM_STATES_IN").context("ONECAT_GLM_STATES_IN not set")?;
    let setup = Setup::from_env("ONECAT_GLM_PACK", 131_072, 2048)?;
    let context = setup.plan.max_context;
    setup.on_cards(|card| time_split_steps(card, &mut setup.load(card)?, &path, context))
}

pub(super) fn time_split_steps(
    card: &Card<'_>,
    runner: &mut GlmLoopRank,
    path: &str,
    context: usize,
) -> Result<()> {
    const BEFORE: usize = 4;
    const STEPS: usize = 8;
    let words: Vec<i32> = (0..997).map(|i| i * 131 + 7).collect();
    let (stream, width) = (card.sess.compute_stream(), runner.dims.hidden);
    let read = |runner: &mut GlmLoopRank, first: usize, rows: usize| -> Result<f64> {
        let received = real_rows(path, first, rows, width)?;
        runner.link.set_received(&received, stream)?;
        let input = step_input(&words, &[(FIRST, first..first + rows)], context);
        let (dims, last) = (input.forward_dims(), [rows as i32 - 1]);
        runner.prepare_step(&card.sess, &input, stream)?;
        card.sync()?;
        let started = Instant::now();
        runner.forward_prepared(&card.sess, card.comm.as_ref(), dims, Some(&last), stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(started.elapsed().as_secs_f64() * 1000.0)
    };
    for n in 0..BEFORE {
        read(runner, n * 2048, 2048)?;
    }
    let own = (runner.whole_rows, runner.expert_rows);
    for rows in [128, 192, 256, 368, 496, 688, 992] {
        let (mut line, mut first) = (format!("{rows} rows:"), None);
        for (name, split) in [
            ("whole", (usize::MAX, 0)),
            ("attention in halves", (64, 1024)),
            ("all in halves", (64, 0)),
        ] {
            (runner.whole_rows, runner.expert_rows) = split;
            let mut all = 0.0;
            for n in 0..STEPS {
                all += read(runner, BEFORE * 2048 + n * rows, rows)?;
            }
            let residual = DevicePtr::from_buf(&runner.buf.residual);
            let left: Vec<u16> = ops_mem::read_device_vec(residual, rows * width, stream)?;
            let first = first.get_or_insert_with(|| left.clone());
            let other = first.iter().zip(&left).filter(|(a, b)| a != b).count();
            line += &format!(
                " {name} {:.1} ms ({other} other numbers)",
                all / STEPS as f64
            );
        }
        card.say(&line);
    }
    (runner.whole_rows, runner.expert_rows) = own;
    Ok(())
}

/// Milliseconds of every block of a step, each run on its own.
fn time_blocks(
    runner: &mut GlmLoopRank,
    card: &Card<'_>,
    context: usize,
    at: usize,
    tokens: usize,
) -> Result<()> {
    let (sess, comm, stream) = (&card.sess, card.comm.as_ref(), card.sess.compute_stream());
    let words: Vec<i32> = (0..997).map(|i| i * 131 + 7).collect();
    let input = step_input(&words, &[(FIRST, at..at + tokens)], context);
    receive_rows(runner, tokens, stream)?;
    runner.prepare_step(sess, &input, stream)?;
    let step = runner.whole_step(sess, comm, input.forward_dims(), stream);
    let passes = runner.schedule.passes.clone();
    let mut best = vec![(f64::MAX, f64::MAX); passes.len()];
    let mut spreads = vec![(0, 0, 0); passes.len()];
    for _ in 0..4 {
        runner.open_stage(&step)?;
        let mut shared = Shared::default();
        for (i, pass) in passes.iter().enumerate() {
            card.sync()?;
            let started = Instant::now();
            runner.attention_block(i, &mut shared, &step)?;
            ops_mem::stream_sync(stream)?;
            let attention = started.elapsed().as_secs_f64() * 1000.0;
            card.sync()?;
            let started = Instant::now();
            runner.ffn_block(i, &step)?;
            ops_mem::stream_sync(stream)?;
            let experts = started.elapsed().as_secs_f64() * 1000.0;
            best[i] = (best[i].0.min(attention), best[i].1.min(experts));
            if tokens > GRAPH_TOKENS as usize
                && matches!(runner.layers[pass.layer].ffn, FfnWeights::Moe(_))
            {
                let ids = runner.buf.read(runner.buf.ffn.ids);
                spreads[i] = spread(&ops_mem::read_device_vec(
                    ids,
                    tokens * runner.dims.top_k,
                    stream,
                )?);
            }
            if pass.closes_cycle {
                runner.close_cycle(i, &step)?;
            }
        }
    }
    card.say(&format!("{tokens} tokens behind {at}:"));
    for ((pass, (attention, experts)), (took, most, tiles)) in
        passes.iter().zip(&best).zip(&spreads)
    {
        card.say(&format!(
            "  layer {} cycle {}: attention {attention:.3} ms{}, feed-forward {experts:.3} ms; {took} experts, {most} rows at most, {tiles} tiles",
            pass.layer,
            pass.cycle,
            if pass.searches { " with search" } else { "" }
        ));
    }
    Ok(())
}

#[test]
#[ignore = "needs GPUs and a packed model"]
fn time_of_every_block_gpu() -> Result<()> {
    let setup = Setup::from_env("ONECAT_GLM_PACK", 262_144, 2048)?;
    let context = setup.plan.max_context;
    on_every_card(setup.tp, |card| {
        let mut runner = setup.load(card)?;
        let large = runner.buf.piece_rows;
        if std::env::var_os("ONECAT_GLM_STATES_IN").is_some() {
            // Real rows make sense only from the start of their text on.
            return time_blocks(&mut runner, card, context, 0, large);
        }
        for at in [3_000, 30_000, 120_000, 250_000] {
            for tokens in [1, DRAFTED, large] {
                time_blocks(&mut runner, card, context, at, tokens)?;
            }
        }
        Ok(())
    })
}

/// Four passes in a row from one graph, short enough for a recorder of single programs.
#[test]
#[ignore = "needs GPUs and a packed model"]
fn time_of_four_passes_gpu() -> Result<()> {
    let setup = Setup::from_env("ONECAT_GLM_PACK", 262_144, 2048)?;
    let context = setup.plan.max_context;
    on_every_card(setup.tp, |card| {
        let mut runner = setup.load(card)?;
        let (sess, stream) = (&card.sess, card.sess.compute_stream());
        let words: Vec<i32> = (0..997).map(|i| i * 131 + 7).collect();
        for tokens in [2, DRAFTED, WIDE] {
            let input = step_input(&words, &[(FIRST, 30_000..30_000 + tokens)], context);
            runner.prepare_step(sess, &input, stream)?;
            let step = runner.whole_step(sess, card.comm.as_ref(), input.forward_dims(), stream);
            let passes = &runner.schedule.passes;
            let first = (1..passes.len())
                .find(|&i| passes[i].searches)
                .context("no pass that searches")?;
            let last = (first + 4).min(passes.len());
            let graphs = GraphCache::new(sess)?;
            graphs.begin_capture(stream)?;
            let mut shared = Shared::default();
            for i in first..last {
                runner.attention_block(i, &mut shared, &step)?;
                runner.ffn_block(i, &step)?;
            }
            graphs.end_capture(1, stream)?;
            let ms = time_graph(card, &graphs, 1)?;
            card.say(&format!(
                "{tokens} tokens through passes {first} to {}: {ms:.3} ms",
                last - 1
            ));
        }
        Ok(())
    })
}

/// Rounds as the engine runs them, from a graph of the whole stage.
/// Tokens in a row share experts: (tokens, different experts they took) on real text, on average over layers 20 to 75.
const REAL_PICKS: [(usize, usize); 6] = [(1, 8), (2, 14), (4, 23), (8, 38), (16, 61), (32, 92)];

/// `picks` picks that go round `among` different experts.
fn picks_among(among: usize, picks: usize, experts: usize) -> Vec<i32> {
    let one = |i: usize| (i % among * 67 % experts) as i32;
    (0..picks).map(one).collect()
}

/// Rounds as long as with real words: random weights send too many or too few words to the same experts.
#[test]
#[ignore = "needs GPUs and a packed model"]
fn time_of_whole_rounds_gpu() -> Result<()> {
    let setup = Setup::from_env("ONECAT_GLM_PACK", 262_144, 2048)?;
    let context = setup.plan.max_context;
    on_every_card(setup.tp, |card| {
        let mut runner = setup.load(card)?;
        let graphs = GraphCache::new(&card.sess)?;
        let stream = card.sess.compute_stream();
        let widths = || (1..).zip([2, DRAFTED, 2 * DRAFTED, WIDE]);
        let (experts, top_k) = (runner.dims.experts, runner.dims.top_k);
        let mut picks = Vec::new();
        for (key, rows) in widths() {
            let among = REAL_PICKS.iter().find(|(tokens, _)| *tokens == rows);
            let among = among.context("no such number of tokens")?.1.min(experts);
            let ids = picks_among(among, rows * top_k, experts);
            let buffer = card.sess.alloc_buffer(ids.len() * 4)?;
            buffer.copy_from_host_slice(&ids, stream)?;
            use_picks(Some(DevicePtr::from_buf(&buffer)));
            picks.push(buffer);
            let dims = runner.prepare_verify_capture(1, rows, stream)?;
            capture(card, &mut runner, &graphs, key, dims)?;
        }
        use_picks(None);
        let words: Vec<i32> = (0..997).map(|i| i * 131 + 7).collect();
        for at in [3_000, 30_000, 120_000, 250_000] {
            for (key, rows) in widths() {
                let input = step_input(&words, &[(FIRST, at..at + rows)], context);
                runner.prepare_verify_replay(&input, 1, rows, stream)?;
                let ms = time_graph(card, &graphs, key)?;
                card.say(&format!(
                    "captured step of {rows} tokens behind {at}: {ms:.3} ms"
                ));
            }
        }
        Ok(())
    })
}

/// What the first rank of a stage has left for context, as a server for four sequences of up to 512K tokens starts it.
#[test]
#[ignore = "needs a GPU for every card of the stage, or ONECAT_GLM_SOLO"]
fn memory_of_a_server_gpu() -> Result<()> {
    let setup = Setup::for_users(4, "ONECAT_GLM_PACK", 524_288, 2048)?;
    let drafter = std::env::var_os("ONECAT_GLM_DRAFTER").map(PathBuf::from);
    setup.on_cards(|card| {
        let runner = setup.load_with(card, drafter.as_deref())?;
        let cache = &runner.cache;
        let info = device_query(card.sess.device_id())?;
        println!(
            "rank {}: {} tokens of context, {} of them on the card, {} kept slots, {} of {} MiB still free",
            card.rank,
            cache.usable_blocks * BLOCK,
            cache.blocks_on_card() * BLOCK,
            cache.snapshots,
            info.free_vram_bytes >> 20,
            info.total_vram_bytes >> 20,
        );
        Ok(())
    })
}

#[test]
#[ignore = "needs GPUs and a packed layer with all experts"]
fn time_of_all_experts_gpu() -> Result<()> {
    let setup = Setup::from_env("ONECAT_GLM_EXPERTS", 4096, 2048)?;
    let (experts, top_k) = (setup.model.num_experts, setup.model.num_experts_per_tok);
    let hidden = setup.model.hidden_size;
    setup.on_cards(|card| {
        let (sess, stream) = (&card.sess, card.sess.compute_stream());
        let arena = setup.arena(card)?;
        let layer = (0..setup.model.num_hidden_layers)
            .find(|l| arena.has(&format!("layers.{l}.ffn.experts.fitq_meta")))
            .context("no layer with FITQ experts")?;
        let lp = format!("layers.{layer}");
        let weights = bind_fitq_layer(sess, &arena, &lp, experts as i32, stream)?;
        let spread = [1usize, 4, 8, 16, 64, 512, 2048].map(|tokens| (tokens, experts));
        for (tokens, among) in REAL_PICKS.into_iter().chain(spread) {
            // Every token has experts of its own choice, spread evenly over all of them: more are never needed.
            let ids: Vec<i32> = match among == experts {
                true => (0..tokens * top_k)
                    .map(|i| (i / top_k * 89 + i % top_k * 31 + i / top_k / experts) % experts)
                    .map(|expert| expert as i32)
                    .collect(),
                false => picks_among(among, tokens * top_k, experts),
            };
            let need = weights.workspace_bytes(
                tokens as i32,
                hidden as i32,
                top_k as i32,
                experts as i32,
            )?;
            let work = sess.alloc_buffer(need)?;
            let d_ids = sess.alloc_buffer(ids.len() * 4)?;
            d_ids.copy_from_host_slice(&ids, stream)?;
            let d_weights = sess.alloc_buffer(ids.len() * 4)?;
            d_weights.copy_from_host_slice(&vec![0.3125f32; ids.len()], stream)?;
            let rows: Vec<u16> = (0..tokens * hidden)
                .map(|i| f32_to_f16(((i * 7919) % 2003) as f32 / 1000.0 - 1.0))
                .collect();
            let input = sess.alloc_buffer(rows.len() * 2)?;
            input.copy_from_host_slice(&rows, stream)?;
            let output = sess.alloc_buffer(rows.len() * 2)?;
            let mut best = f64::MAX;
            for _ in 0..8 {
                card.sync()?;
                let started = Instant::now();
                run_fitq_experts(
                    sess,
                    &weights,
                    DevicePtr::from_buf(&input),
                    DevicePtr::from_buf(&d_ids),
                    DevicePtr::from_buf(&d_weights),
                    DeviceMutPtr::from_buf(&output),
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    DeviceMutPtr::from_buf(&work),
                    work.len(),
                    tokens as i32,
                    experts as i32,
                    top_k as i32,
                    hidden as i32,
                    0.0,
                    None,
                    stream,
                )?;
                ops_mem::stream_sync(stream)?;
                best = best.min(started.elapsed().as_secs_f64() * 1000.0);
            }
            let used = ids.iter().collect::<HashSet<_>>().len();
            card.say(&format!(
                "layer {layer}, width {}: {tokens} tokens on {used} experts in {best:.3} ms",
                weights.inter_local
            ));
        }
        Ok(())
    })
}
