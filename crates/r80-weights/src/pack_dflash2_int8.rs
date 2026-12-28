// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Packs a DFlash2 drafter on its own, in INT8, for the cards that hold the target's output head.

//! The drafter scores words with the target's head and reads the target's word table. The table only gives eight rows
//! per draft, so it goes into a file of its own that stays in CPU memory.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use tracing::info;

use crate::PackSummary;
use crate::fitq_folder::RELEASED;
use crate::pack_dflash2::{DFLASH2_META_LEN, DFlash2SourceKind, DFlash2Spec, inspect_dflash2_spec};
use crate::pack_dsv41_fitq::prepare_v41_vocab_head_sharded;
use crate::pack_dsv41_layers::{
    PreparedShardedEntry, emit_rep_bytes, emit_rep_fp16, finalize_and_verify,
    write_sharded_entries_parallel,
};
use crate::pack_mistral5_layers::{
    prepare_sharded_linear_sm8, push_sm8_rep_entries, push_sm8_sharded_ranks, read_linear_f32,
};
use crate::pack_qwen4_aux::{packer_threads, write_ranks_parallel};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::StreamingOnecwWriter;

/// The target's word table beside the rank files: one FP16 tensor, `embed_tokens.weight`.
pub const WORD_TABLE_FILE: &str = "word_table.1cw";
const ARCH: &str = "DFlash2DraftModel";
const WORD_TABLE_KEYS: [&str; 4] = [
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
    "embed.weight",
];
/// Inputs that share one scale, and so the smallest piece of a matrix's inputs.
const SCALE_GROUP: usize = 128;
/// `fc` is stored this much smaller. The RMSNorm behind it takes the factor out again, and a few huge values in the
/// target's hidden state cannot leave the range of FP16 on the way there.
const CONTEXT_SCALE: f32 = 1.0 / 16.0;

#[derive(Debug, Clone, Copy)]
pub struct DrafterPackOptions<'a> {
    pub tp_size: usize,
    /// Safetensors with the target's word table, or a folder that has them.
    pub words_from: &'a Path,
    pub dedup_replicated: bool,
    pub checksum: bool,
}

/// The parts every card gets as they are.
fn check(spec: &DFlash2Spec, tp: usize) -> Result<()> {
    ensure!(
        spec.source_kind == DFlash2SourceKind::Safetensors,
        "an INT8 drafter is packed from safetensors"
    );
    ensure!((1..=4).contains(&tp), "{tp} cards: 1 to 4 are supported");
    let (q, kv, d) = (
        spec.num_attention_heads,
        spec.num_key_value_heads,
        spec.head_dim,
    );
    ensure!(
        q.is_multiple_of(tp)
            && kv.is_multiple_of(tp)
            && kv > 0
            && q.is_multiple_of(kv)
            && (q / tp * d).is_multiple_of(SCALE_GROUP)
            && spec.intermediate_size.is_multiple_of(tp * SCALE_GROUP)
            && spec.hidden_size.is_multiple_of(SCALE_GROUP),
        "{q} heads, {kv} key heads of {d} and a width of {} do not divide over {tp} cards",
        spec.intermediate_size
    );
    Ok(())
}

/// `[gate; up]` of each card in one matrix.
fn gate_up(
    store: &RawSafetensorsStore,
    layer: &str,
    tp: usize,
) -> Result<Vec<PreparedShardedEntry>> {
    let (gate, shape) = read_linear_f32(store, &format!("{layer}.mlp.gate_proj"))?;
    let (up, up_shape) = read_linear_f32(store, &format!("{layer}.mlp.up_proj"))?;
    ensure!(
        shape == up_shape && shape[0].is_multiple_of(tp),
        "{layer}: gate {shape:?} and up {up_shape:?} for {tp} cards"
    );
    let (rows, cols) = (shape[0] / tp, shape[1]);
    let ranks = (0..tp).map(|r| {
        let own = r * rows * cols..(r + 1) * rows * cols;
        Ok([&gate[own.clone()], &up[own]].concat())
    });
    let mut out = Vec::with_capacity(2);
    let name = format!("dflash2.{layer}.mlp.gate_up_proj");
    push_sm8_sharded_ranks(&mut out, &name, ranks, 2 * rows, cols, 1)?;
    Ok(out)
}

/// Writes the target's word table for CPU RAM and returns its size.
pub(crate) fn write_word_table(
    from: &Path,
    out: &Path,
    hidden: usize,
    checksum: bool,
) -> Result<u64> {
    let released = from.join(RELEASED);
    let store = RawSafetensorsStore::open(if released.is_dir() { &released } else { from })?;
    let key = store
        .resolve_key(&WORD_TABLE_KEYS)
        .with_context(|| format!("no word table in '{}'", from.display()))?;
    let shape = store.meta(&key).map(|m| m.shape.clone());
    ensure!(
        shape
            .as_ref()
            .is_some_and(|s| s.len() == 2 && s[1] == hidden),
        "the word table is {shape:?}, the drafter reads rows of {hidden}"
    );
    let path = out.join(WORD_TABLE_FILE);
    let mut writer = [StreamingOnecwWriter::create(
        path, 0, 1, 1, 1, 0, None, None, ARCH, false,
    )?];
    emit_rep_fp16(&mut writer, &store, &key, "embed_tokens.weight", checksum)?;
    writer[0].finish_replicated_phase()?;
    let stats = finalize_and_verify(writer.into(), false)?;
    Ok(stats.iter().map(|s| s.file_bytes).sum())
}

/// Writes `rank{N}.1cw` and the word table into `out`.
pub fn pack_dflash2_drafter(
    drafter: &Path,
    out: &Path,
    opts: &DrafterPackOptions<'_>,
) -> Result<PackSummary> {
    let started = Instant::now();
    let (tp, checksum) = (opts.tp_size, opts.checksum);
    let spec = inspect_dflash2_spec(drafter)?;
    check(&spec, tp)?;
    let store = RawSafetensorsStore::open(drafter)?;
    let mut writers = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                0,
                Some(0),
                Some(spec.num_layers),
                ARCH,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let meta: Vec<u8> = spec
        .encode_meta_i32()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    emit_rep_bytes(
        &mut writers,
        "dflash2.meta",
        &meta,
        "int32",
        "row_major",
        vec![DFLASH2_META_LEN as i64],
        checksum,
    )?;
    let layers: Vec<String> = (0..spec.num_layers)
        .map(|l| format!("layers.{l}"))
        .collect();
    let mut as_is: Vec<String> = [
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
    ]
    .map(String::from)
    .to_vec();
    let mut matrices = vec!["fc".to_string()];
    for l in &layers {
        as_is.extend(
            [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "attention_conv.base_kernel",
                "mlp_conv.base_kernel",
            ]
            .map(|name| format!("{l}.{name}")),
        );
        matrices.extend(
            ["attention_conv", "mlp_conv"].map(|conv| format!("{l}.{conv}.kernel_projection")),
        );
    }
    for name in &as_is {
        let to = format!("dflash2.{name}");
        emit_rep_fp16(&mut writers, &store, name, &to, checksum)?;
    }
    for name in &matrices {
        let (mut rows, shape) = read_linear_f32(&store, name)?;
        if name == "fc" {
            rows.iter_mut().for_each(|v| *v *= CONTEXT_SCALE);
        }
        let mut entries = Vec::with_capacity(2);
        let to = format!("dflash2.{name}");
        push_sm8_rep_entries(&mut entries, &to, &rows, shape[0], shape[1], 1)?;
        for e in entries {
            emit_rep_bytes(
                &mut writers,
                &e.name,
                &e.bytes,
                e.dtype,
                e.layout,
                e.shape,
                checksum,
            )?;
        }
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    for l in &layers {
        // Outputs are split over the cards for queries, keys and values, inputs for the way back.
        for (name, axis) in [
            ("self_attn.q_proj", 0),
            ("self_attn.k_proj", 0),
            ("self_attn.v_proj", 0),
            ("self_attn.o_proj", 1),
            ("mlp.down_proj", 1),
        ] {
            let (from, to) = (format!("{l}.{name}"), format!("dflash2.{l}.{name}"));
            let parts =
                prepare_sharded_linear_sm8(&store, &from, &to, axis, tp, 1, packer_threads())?;
            write_sharded_entries_parallel(&mut writers, &parts, checksum)?;
        }
        write_sharded_entries_parallel(&mut writers, &gate_up(&store, l, tp)?, checksum)?;
        write_ranks_parallel(&mut writers, |_, w| w.flush_data())?;
    }
    for table in ["predecessor_codebook", "successor_codebook"] {
        let from = format!("candidate_selector.{table}");
        let to = format!("dflash2.{from}");
        let (entry, ..) = prepare_v41_vocab_head_sharded(&store, &from, &to, false, tp)?;
        write_sharded_entries_parallel(&mut writers, &[entry], checksum)?;
    }
    let stats = finalize_and_verify(writers, false)?;
    let words = write_word_table(opts.words_from, out, spec.hidden_size, checksum)?;
    let summary = PackSummary {
        out_dir: out.to_path_buf(),
        model_arch: ARCH.to_string(),
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes: words + stats.iter().map(|s| s.file_bytes).sum::<u64>(),
        arena_bytes: stats.iter().map(|s| s.arena_bytes).max().unwrap_or(0),
        replicated_bytes: stats.first().map_or(0, |s| s.replicated_bytes),
        elapsed_s: started.elapsed().as_secs_f64(),
        has_mtp: false,
        has_dflash2: true,
    };
    info!(
        layers = spec.num_layers,
        target_layers = ?spec.target_layer_ids,
        card_mb = summary.arena_bytes >> 20,
        word_table_mb = words >> 20,
        "packed the drafter"
    );
    Ok(summary)
}

#[cfg(test)]
#[path = "pack_dflash2_int8_tests.rs"]
mod tests;
