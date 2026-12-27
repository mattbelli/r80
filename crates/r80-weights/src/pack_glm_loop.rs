// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Packs one pipeline stage of GLM-5.4 with FITQ 2.0 experts into `.1cw` rank files.

//! Source: `config.json`, a FITQ 2.0 folder with the routed experts and, in `released/`, everything else as it was
//! released, in any number of safetensors files. Heads and expert widths are divided as evenly as the kernels allow
//! and the larger part moves to the next rank with every layer, so no head is computed twice and the memory use evens
//! out.

use std::fs;
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use tracing::info;

use crate::PackSummary;
use crate::fitq_folder::{FitqFolder, MANIFEST};
use crate::pack_dflash2_int8::write_word_table;
use crate::pack_dsv41::{compute_stage_layer_range, resolve_pp_partition};
use crate::pack_dsv41_fitq::patch_dsv41_padded_config;
use crate::pack_dsv41_layers::{
    PreparedShardedEntry, emit_rep_fp16, emit_rep_fp32, finalize_and_verify,
    write_sharded_entries_parallel,
};
use crate::pack_fitq::fitq_block_shard;
use crate::pack_fp8_tiles::SIX_BIT_LOSS;
use crate::pack_glm_loop_experts::GlmExperts;
use crate::pack_glm_loop_layers::{GlmLayer, LayerSplit, emit_replicated};
use crate::pack_glm_loop_vision::{has_vision, write_vision_towers};
use crate::pack_mistral5_layers::{push_sm8_sharded_ranks, raw_slice_to_f32_vec};
use crate::pack_qwen4_aux::{
    packer_threads, parallel_bytes_to_fp16_with_threads, run_ordered_pipeline, write_ranks_parallel,
};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{StreamingOnecwWriter, copy_support_files_with_compat};

/// The folder with the tensors that stay as released.
pub(crate) const RELEASED: &str = "released";

/// An expert can be cut every so many columns.
const PART_STEP: usize = 128;

/// Parts of an expert for cards of different size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeSplit {
    /// Width of each rank's part.
    pub widths: Vec<usize>,
    /// Memory of each rank's card. With it, the widest part of every layer goes where most memory is left. Of two
    /// cards that are about even, both get half: a layer is as slow as its widest part.
    pub card_gib: Option<Vec<u32>>,
}

impl MoeSplit {
    /// The width of every rank in every layer, for the bytes that a layer costs per column of width.
    fn by_layer(&self, bytes_per_width: &[usize]) -> Result<Vec<Vec<usize>>> {
        let Some(cards) = &self.card_gib else {
            return Ok(vec![self.widths.clone(); bytes_per_width.len()]);
        };
        ensure!(
            cards.len() == self.widths.len(),
            "{} cards for {} parts of an expert",
            cards.len(),
            self.widths.len()
        );
        let mut left: Vec<i64> = cards.iter().map(|&gib| i64::from(gib) << 30).collect();
        let mut widest_first = self.widths.clone();
        widest_first.sort_unstable_by(|a, b| b.cmp(a));
        let layer = |&bytes: &usize| {
            let mut ranks: Vec<usize> = (0..left.len()).collect();
            ranks.sort_by_key(|&r| std::cmp::Reverse(left[r]));
            let mut widths = vec![0; ranks.len()];
            let half = widest_first.iter().sum::<usize>() / 2;
            let uneven = ((widest_first[0] - half) * bytes) as i64;
            let even = ranks.len() == 2
                && half.is_multiple_of(PART_STEP)
                && left[ranks[0]] - left[ranks[1]] < uneven;
            for (&rank, &width) in ranks.iter().zip(&widest_first) {
                widths[rank] = if even { half } else { width };
                left[rank] -= (widths[rank] * bytes) as i64;
            }
            widths
        };
        Ok(bytes_per_width.iter().map(layer).collect())
    }
}

/// What depends on the cards of a stage.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GlmLoopChoices {
    /// Without it, as even as possible: the widest parts are spread over the ranks expert by expert.
    pub moe_split: Option<MoeSplit>,
    /// The FP8 matrices of the attention and the MLPs become E2M3, which is a quarter smaller and leaves three of four
    /// numbers as they were, unless a matrix loses more than this part of its sum of squares. 0 keeps all as released.
    /// Without a number: `SIX_BIT_LOSS`.
    pub dense_loss: Option<f64>,
    /// The output head in FP16 for V100s instead of the 8 bits that A100s read.
    pub head_fp16: bool,
}

#[derive(Debug, Clone)]
pub struct GlmLoopPackOptions {
    pub tp_size: usize,
    pub pp_size: usize,
    pub pp_stage: usize,
    /// Layers per stage, comma separated.
    pub layer_split: Option<String>,
    pub choices: GlmLoopChoices,
    pub dedup_replicated: bool,
    pub checksum: bool,
    /// Packs layers whose encoder zeroed whole experts. Only for tests.
    pub allow_zeroed_experts: bool,
}

/// Sizes from `config.json`. Everything is required: a guess would only show up as wrong output.
pub(crate) struct GlmShape {
    pub(crate) layers: usize,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) heads: usize,
    pub(crate) q_lora: usize,
    pub(crate) kv_lora: usize,
    pub(crate) qk_nope: usize,
    pub(crate) qk_rope: usize,
    pub(crate) v_head: usize,
    pub(crate) index_heads: usize,
    pub(crate) index_dim: usize,
    pub(crate) dense_layers: usize,
    pub(crate) inter: usize,
    pub(crate) moe_inter: usize,
    pub(crate) experts: usize,
    pub(crate) looped: Range<usize>,
    pub(crate) cycles: usize,
}

impl GlmShape {
    fn read(text: &Value) -> Result<Self> {
        let get = |key: &str| -> Result<usize> {
            text.get(key)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .with_context(|| format!("config.json has no '{key}'"))
        };
        let first_looped = get("loop_prelude_layers")?;
        Ok(Self {
            layers: get("num_hidden_layers")?,
            hidden: get("hidden_size")?,
            vocab: get("vocab_size")?,
            heads: get("num_attention_heads")?,
            q_lora: get("q_lora_rank")?,
            kv_lora: get("kv_lora_rank")?,
            qk_nope: get("qk_nope_head_dim")?,
            qk_rope: get("qk_rope_head_dim")?,
            v_head: get("v_head_dim")?,
            index_heads: get("index_n_heads")?,
            index_dim: get("index_head_dim")?,
            dense_layers: get("first_k_dense_replace")?,
            inter: get("intermediate_size")?,
            moe_inter: get("moe_intermediate_size")?,
            experts: get("n_routed_experts")?,
            looped: first_looped..first_looped + get("loop_layers")?,
            cycles: get("loop_cycles")?,
        })
    }

    /// The work of each rank in one layer.
    fn split(&self, tp: usize, layer: usize, moe_split: Option<&[usize]>) -> Result<LayerSplit> {
        let turned = |turn: usize| -> Result<Vec<_>> {
            (0..tp)
                .map(|r| fitq_block_shard(self.moe_inter, r, tp, layer + turn))
                .collect()
        };
        let shared = match moe_split {
            None => turned(0)?,
            Some(widths) => {
                ensure!(
                    widths.len() == tp
                        && widths.iter().sum::<usize>() == self.moe_inter
                        && widths.iter().all(|w| *w > 0 && w.is_multiple_of(PART_STEP)),
                    "expert widths {widths:?} must be {tp} multiples of {PART_STEP} that add up to {}",
                    self.moe_inter
                );
                let mut first = 0;
                widths
                    .iter()
                    .map(|&w| {
                        first += w;
                        (first - w, w)
                    })
                    .collect()
            }
        };
        let (even, extra) = (self.heads / tp, self.heads % tp);
        let heads = (0..tp)
            .map(|r| {
                let part = if extra == 0 { r } else { (r + layer) % tp };
                (
                    part * even + part.min(extra),
                    even + usize::from(part < extra),
                )
            })
            .collect();
        ensure!(
            self.inter.is_multiple_of(self.moe_inter),
            "dense width {} is not a multiple of the expert width {}",
            self.inter,
            self.moe_inter
        );
        let ratio = self.inter / self.moe_inter;
        let dense = shared
            .iter()
            .map(|&(a, n)| (a * ratio, n * ratio))
            .collect();
        // Parts of different size change the rank with every expert: all ranks wait for the one with the most work.
        let even = shared.iter().all(|&(_, n)| n == shared[0].1);
        let routed = if moe_split.is_some() || even {
            vec![shared.clone()]
        } else {
            (0..self.experts)
                .map(|e| turned(wide_turn(e, tp)))
                .collect::<Result<_>>()?
        };
        Ok(LayerSplit {
            heads,
            shared,
            routed,
            dense,
        })
    }
}

/// Which rank takes the widest part of an expert, counted from the one with the widest part of the shared expert. The
/// shared expert works for every token, so that rank gets only 3 of 11 experts when the other two get 4 each.
fn wide_turn(expert: usize, tp: usize) -> usize {
    let at = expert % (4 * tp - 1);
    if at < 3 * tp {
        at % tp
    } else {
        at - 3 * tp + 1
    }
}

/// Whether a folder holds GLM-5.4 with FITQ 2.0 experts.
pub(crate) fn has_glm_fitq_experts(model_dir: &Path) -> bool {
    model_dir.join(MANIFEST).is_file() && model_dir.join(RELEASED).is_dir()
}

/// The output head, its rows divided by the ranks and padded with zeros: in the 8 bits that the tensor cores of an A100
/// read, with a scale per 128 inputs, or in FP16. Returns the rows of all ranks together as well.
fn output_head(
    released: &RawSafetensorsStore,
    shape: &GlmShape,
    tp: usize,
    fp16: bool,
) -> Result<(Vec<PreparedShardedEntry>, usize)> {
    let (from, bf16) = ("lm_head.weight", RawStDtype::Bf16);
    let found = released.meta(from).map(|m| (m.dtype, &m.shape[..]));
    let want = (bf16, &[shape.vocab, shape.hidden][..]);
    ensure!(
        found == Some(want),
        "the output head is {found:?}, expected {want:?}"
    );
    let (rows, cols) = (shape.vocab.div_ceil(tp).next_multiple_of(64), shape.hidden);
    let first = |rank: usize| (rank * rows).min(shape.vocab);
    let mut out = Vec::new();
    if fp16 {
        let part = |rank: usize| {
            let count = first(rank + 1) - first(rank);
            let mut part = released.read_row_slice(from, first(rank), count)?;
            part.resize(2 * rows * cols, 0);
            parallel_bytes_to_fp16_with_threads(bf16, &part, packer_threads())
        };
        out.push(PreparedShardedEntry {
            name: from.into(),
            dtype: "fp16",
            layout: "row_major",
            shape: vec![rows as i64, cols as i64],
            per_rank: (0..tp).map(part).collect::<Result<_>>()?,
        });
    } else {
        // A few rows at a time: in FP32 those of one rank are large enough.
        let part = |rank: usize| {
            let mut values = Vec::with_capacity(rows * cols);
            for at in (first(rank)..first(rank + 1)).step_by(4096) {
                let count = (first(rank + 1) - at).min(4096);
                let some = released.read_row_slice(from, at, count)?;
                values.extend(raw_slice_to_f32_vec(bf16, &some)?);
            }
            values.resize(rows * cols, 0.0);
            Ok(values)
        };
        push_sm8_sharded_ranks(&mut out, "lm_head", (0..tp).map(part), rows, cols, 1)?;
    }
    Ok((out, tp * rows))
}

/// Packs one stage. Stages may use different numbers of ranks; each is packed by its own call.
pub fn pack_glm_loop_stage(
    model_dir: &Path,
    out_dir: &Path,
    opts: &GlmLoopPackOptions,
) -> Result<PackSummary> {
    let started = Instant::now();
    let config = model_dir.join("config.json");
    let root: Value = serde_json::from_str(
        &fs::read_to_string(&config).with_context(|| format!("reading '{}'", config.display()))?,
    )?;
    let shape = GlmShape::read(root.get("text_config").unwrap_or(&root))?;
    let arch = root["architectures"][0]
        .as_str()
        .context("config.json names no architecture")?;
    let (tp, pp, stage) = (opts.tp_size, opts.pp_size, opts.pp_stage);
    ensure!(
        (1..=8).contains(&tp),
        "tensor parallel size {tp} is outside 1-8"
    );
    let split = opts.layer_split.as_deref();
    let partition = resolve_pp_partition(shape.layers, pp, split)?;
    let (start, end) = compute_stage_layer_range(shape.layers, pp, stage, split)?;
    for cut in [start, end] {
        if cut > shape.looped.start && cut < shape.looped.end {
            bail!(
                "a stage ends inside the loop (layer {cut}): layers {}-{} must stay together",
                shape.looped.start,
                shape.looped.end - 1
            );
        }
    }
    let (is_first, is_last) = (start == 0, end == shape.layers);
    let released = &RawSafetensorsStore::open(&model_dir.join(RELEASED))?;
    let folder = &FitqFolder::open(model_dir)?;
    fs::create_dir_all(out_dir)?;
    let shape = &shape;
    let dense_loss = opts.choices.dense_loss.unwrap_or(SIX_BIT_LOSS);
    let layer = |layer: usize| GlmLayer {
        released,
        layer,
        shape,
        dense_loss,
    };
    let experts = |layer: usize| GlmExperts {
        folder,
        layer,
        shape,
    };
    info!(
        model = %model_dir.display(),
        pp, tp, stage, start, end,
        "packing GLM-5.4 stage with FITQ 2.0 experts"
    );
    let mut writers = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                pp as u32,
                stage as u32,
                Some(start),
                Some(end),
                arch,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let rep = &mut writers;
    if is_first {
        let key = "model.language_model.embed_tokens.weight";
        let table = released.meta(key).map(|m| m.shape.as_slice());
        ensure!(
            table == Some(&[shape.vocab, shape.hidden]),
            "embeddings are {table:?}, expected {} x {}",
            shape.vocab,
            shape.hidden
        );
        // The cards read their few rows per step from CPU RAM.
        write_word_table(model_dir, out_dir, shape.hidden, opts.checksum)?;
        if has_vision(released) {
            write_vision_towers(&root, released, out_dir, tp, opts.checksum)?;
        }
    }
    if start <= shape.looped.start && shape.looped.end <= end {
        for cycle in 0..shape.cycles {
            for part in ["weight", "bias"] {
                emit_rep_fp32(
                    rep,
                    released,
                    &format!("loop_region_gate_1_{cycle}.{part}"),
                    &format!("loop_gates.{cycle}.{part}"),
                    opts.checksum,
                )?;
            }
        }
    }
    if is_last {
        let key = "model.language_model.norm.weight";
        emit_rep_fp16(rep, released, key, "norm.weight", opts.checksum)?;
    }
    run_ordered_pipeline(
        end - start,
        4,
        packer_threads().min(4),
        |i| layer(start + i).replicated_entries(),
        |_, entries| emit_replicated(rep, entries, opts.checksum),
    )?;
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    let widths = match &opts.choices.moe_split {
        Some(split) => {
            let costs = (start..end).map(|l| {
                let experts = match layer(l).is_dense() {
                    true => 0,
                    false => experts(l).bytes_per_width()?,
                };
                Ok(layer(l).bytes_per_width() + experts)
            });
            split.by_layer(&costs.collect::<Result<Vec<_>>>()?)?
        }
        None => Vec::new(),
    };
    let mut zeroed = 0;
    for l in start..end {
        let cuts = shape.split(tp, l, widths.get(l - start).map(Vec::as_slice))?;
        layer(l).emit_sharded(&mut writers, &cuts, opts.checksum)?;
        if !layer(l).is_dense() {
            let allow_zeroed = opts.allow_zeroed_experts;
            zeroed += experts(l).emit(&mut writers, &cuts.routed, allow_zeroed, opts.checksum)?;
        }
        write_ranks_parallel(&mut writers, |_, w| w.flush_data())?;
        info!(layer = l, "packed");
    }
    let mut padded_vocab = shape.vocab;
    if is_last {
        let head;
        (head, padded_vocab) = output_head(released, shape, tp, opts.choices.head_fp16)?;
        write_sharded_entries_parallel(&mut writers, &head, opts.checksum)?;
    }

    let stats = finalize_and_verify(writers, false)?;
    let copied = copy_support_files_with_compat(model_dir, out_dir)?;
    patch_dsv41_padded_config(out_dir, None, shape.vocab, padded_vocab)?;
    let total_disk: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let elapsed_s = started.elapsed().as_secs_f64();
    let stage_meta = json!({
        "model_arch": arch,
        "model_dir": model_dir.display().to_string(),
        "pp_size": pp,
        "tp_size": tp,
        "pp_stage": stage,
        "pp_partition": partition,
        "start_layer": start,
        "end_layer": end,
        "num_experts": shape.experts,
        "expert_widths": widths,
        "dedup_replicated": opts.dedup_replicated,
        "shard_lm_head": true,
        "zeroed_expert_matrices": zeroed,
        "dense_bits": if dense_loss > 0.0 { 6 } else { 8 },
        "expert_weights_sha256": folder.weights_sha256(),
        "total_disk_bytes": total_disk,
        "pack_elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
        "copied_files": copied,
    });
    fs::write(
        out_dir.join("stage_info.json"),
        serde_json::to_vec_pretty(&stage_meta)?,
    )?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch.to_string(),
        tp_size: tp,
        pp_size: pp,
        total_disk_bytes: total_disk,
        arena_bytes: stats.iter().map(|s| s.arena_bytes).max().unwrap_or(0),
        replicated_bytes: stats.first().map_or(0, |s| s.replicated_bytes),
        elapsed_s,
        has_mtp: false,
        has_dflash2: false,
    })
}

#[cfg(test)]
#[path = "pack_glm_loop_tests.rs"]
mod tests;
