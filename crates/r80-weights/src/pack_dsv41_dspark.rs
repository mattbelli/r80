// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust parallel DSpark5 3-layer speculative drafter `.1cw` packer.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use serde_json::Value;

use crate::auto_pack::PackSummary;
use crate::pack_dsv41::DsparkPackOptions;
use crate::pack_dsv41_fitq::{
    dsv41_padded_heads, patch_dsv41_padded_config, prepare_v41_fp8_col_tp3_dup,
    prepare_v41_fp8_row_tp3_zero, prepare_v41_sink_sharded, prepare_v41_vocab_head_sharded,
};
use crate::pack_dsv41_layers::{
    Fp8Mode, emit_fp8_linear, emit_mxfp4_experts_streaming, emit_rep_bytes, emit_rep_fp16,
    emit_rep_fp32, emit_shared_expert_fp8, finalize_and_verify, load_embed_tokens_fp16,
    write_sharded_entries_parallel,
};
use crate::pack_qwen4_aux::write_ranks_parallel;
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, copy_support_files_with_compat};

/// Packs the DeepSeek-V4.1 DSpark5 3-layer speculative drafter into a TP-sharded `.1cw` sidecar.
pub fn pack_deepseek_v41_dspark(
    model_dir: &Path,
    out_dir: &Path,
    opts: &DsparkPackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)?;
    let cfg: Value = serde_json::from_str(&fs::read_to_string(model_dir.join("config.json"))?)?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let num_layers = text
        .get("num_nextn_predict_layers")
        .or_else(|| cfg.get("num_nextn_predict_layers"))
        .and_then(Value::as_u64)
        .or_else(|| {
            text.get("num_hidden_layers")
                .or_else(|| cfg.get("num_hidden_layers"))
                .and_then(Value::as_u64)
                .filter(|&n| n <= 8)
        })
        .unwrap_or(3) as usize;
    let num_experts = text
        .get("dspark_n_routed_experts")
        .or_else(|| cfg.get("dspark_n_routed_experts"))
        .or_else(|| {
            text.get("n_routed_experts")
                .or_else(|| cfg.get("n_routed_experts"))
                .filter(|v| v.as_u64().is_some_and(|n| n <= 256))
        })
        .and_then(Value::as_u64)
        .unwrap_or(128) as usize;
    let tp = opts.tp_size;
    if !matches!(tp, 1..=4 | 8) {
        bail!("DSpark5 packer requires tp_size in {{1, 2, 3, 4, 8}} (got {tp})");
    }
    let arch = "DSparkDeepseekV41ForCausalLM";
    let last_l = num_layers.saturating_sub(1);

    let store = RawSafetensorsStore::open(model_dir)?;
    let mut writers: Vec<StreamingOnecwWriter> = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                0,
                Some(0),
                Some(num_layers),
                arch,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    // Phase 1: Replicated
    if let Some(ref ef) = opts.embed_from {
        let (eb, esh) = load_embed_tokens_fp16(ef)?;
        emit_rep_bytes(
            &mut writers,
            "embed_tokens.weight",
            &eb,
            "fp16",
            "row_major",
            esh,
            opts.checksum,
        )?;
    }
    emit_fp8_linear(
        &mut writers,
        &store,
        "mtp.0.main_proj",
        "main_proj",
        Fp8Mode::Replicated,
        opts.checksum,
    )?;
    emit_rep_fp16(
        &mut writers,
        &store,
        "mtp.0.main_norm.weight",
        "main_norm.weight",
        opts.checksum,
    )?;
    let last_norm = format!("mtp.{last_l}.norm.weight");
    emit_rep_fp16(
        &mut writers,
        &store,
        &last_norm,
        "norm.weight",
        opts.checksum,
    )?;
    let m_emb = format!("mtp.{last_l}.markov_head.embed.weight");
    emit_rep_fp16(
        &mut writers,
        &store,
        &m_emb,
        "markov_embed.weight",
        opts.checksum,
    )?;
    // How sure the drafter is of its words. The engine cuts its rounds by it.
    let confidence = format!("mtp.{last_l}.confidence_head.proj.weight");
    if store.meta(&confidence).is_some() {
        emit_rep_fp32(
            &mut writers,
            &store,
            &confidence,
            "confidence_head.weight",
            opts.checksum,
        )?;
    }

    for l in 0..num_layers {
        let sp = format!("mtp.{l}");
        let dp = format!("layers.{l}");
        for suffix in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn.q_norm.weight",
            "attn.kv_norm.weight",
        ] {
            emit_rep_fp16(
                &mut writers,
                &store,
                &format!("{sp}.{suffix}"),
                &format!("{dp}.{suffix}"),
                opts.checksum,
            )?;
        }
        for hc in ["hc_attn", "hc_ffn"] {
            emit_rep_fp16(
                &mut writers,
                &store,
                &format!("{sp}.{hc}_fn"),
                &format!("{dp}.{hc}_fn.weight"),
                opts.checksum,
            )?;
            emit_rep_fp32(
                &mut writers,
                &store,
                &format!("{sp}.{hc}_base"),
                &format!("{dp}.{hc}_base"),
                opts.checksum,
            )?;
            emit_rep_fp32(
                &mut writers,
                &store,
                &format!("{sp}.{hc}_scale"),
                &format!("{dp}.{hc}_scale"),
                opts.checksum,
            )?;
        }
        emit_fp8_linear(
            &mut writers,
            &store,
            &format!("{sp}.attn.wq_a"),
            &format!("{dp}.attn.wq_a"),
            Fp8Mode::Replicated,
            opts.checksum,
        )?;
        emit_fp8_linear(
            &mut writers,
            &store,
            &format!("{sp}.attn.wkv"),
            &format!("{dp}.attn.wkv"),
            Fp8Mode::Replicated,
            opts.checksum,
        )?;
        emit_rep_fp16(
            &mut writers,
            &store,
            &format!("{sp}.ffn.gate.weight"),
            &format!("{dp}.ffn.gate.weight"),
            opts.checksum,
        )?;
        emit_rep_fp32(
            &mut writers,
            &store,
            &format!("{sp}.ffn.gate.bias"),
            &format!("{dp}.ffn.gate.bias"),
            opts.checksum,
        )?;
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: Sharded (parallel FP8 single-read + pipelined MXFP4 expert streaming)
    let orig_heads = text
        .get("num_attention_heads")
        .or_else(|| cfg.get("num_attention_heads"))
        .and_then(Value::as_u64)
        .unwrap_or(64) as usize;
    let (padded_heads, pad_groups) = dsv41_padded_heads(orig_heads, tp)?;
    let orig_groups = orig_heads / 8;
    for l in 0..num_layers {
        let sp = format!("mtp.{l}");
        let dp = format!("layers.{l}");
        if pad_groups > 0 {
            let wqb = prepare_v41_fp8_col_tp3_dup(
                &store,
                &format!("{sp}.attn.wq_b"),
                &format!("{dp}.attn.wq_b"),
                orig_groups,
                pad_groups,
                tp,
            )?;
            let woa = prepare_v41_fp8_col_tp3_dup(
                &store,
                &format!("{sp}.attn.wo_a"),
                &format!("{dp}.attn.wo_a"),
                orig_groups,
                pad_groups,
                tp,
            )?;
            let wob = prepare_v41_fp8_row_tp3_zero(
                &store,
                &format!("{sp}.attn.wo_b"),
                &format!("{dp}.attn.wo_b"),
                orig_groups,
                pad_groups,
                tp,
            )?;
            let mut attn_entries = Vec::with_capacity(6);
            attn_entries.extend(wqb);
            attn_entries.extend(woa);
            attn_entries.extend(wob);
            write_sharded_entries_parallel(&mut writers, &attn_entries, opts.checksum)?;
        } else {
            emit_fp8_linear(
                &mut writers,
                &store,
                &format!("{sp}.attn.wq_b"),
                &format!("{dp}.attn.wq_b"),
                Fp8Mode::Col,
                opts.checksum,
            )?;
            emit_fp8_linear(
                &mut writers,
                &store,
                &format!("{sp}.attn.wo_a"),
                &format!("{dp}.attn.wo_a"),
                Fp8Mode::Col,
                opts.checksum,
            )?;
            emit_fp8_linear(
                &mut writers,
                &store,
                &format!("{sp}.attn.wo_b"),
                &format!("{dp}.attn.wo_b"),
                Fp8Mode::Row,
                opts.checksum,
            )?;
        }
        let sk = format!("{sp}.attn.attn_sink");
        let sink_entry = prepare_v41_sink_sharded(&store, &sk, format!("{dp}.attn.attn_sink"), tp)?;
        write_sharded_entries_parallel(&mut writers, &[sink_entry], opts.checksum)?;
        emit_shared_expert_fp8(&mut writers, &store, &sp, &dp, opts.checksum)?;
        emit_mxfp4_experts_streaming(&mut writers, &store, &sp, &dp, num_experts)?;
        write_ranks_parallel(&mut writers, |_r, w| w.flush_data())?;
    }

    // Vocab-sharded Markov transition head [vocab/tp, 256] BF16 (zero-padded at TP=3)
    let mhk = format!("mtp.{last_l}.markov_head.head.weight");
    let (markov_entry, orig_vocab, padded_vocab) =
        prepare_v41_vocab_head_sharded(&store, &mhk, "markov_head.weight", true, tp)?;
    write_sharded_entries_parallel(&mut writers, &[markov_entry], opts.checksum)?;

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    copy_support_files_with_compat(model_dir, out_dir)?;
    patch_dsv41_padded_config(
        out_dir,
        (pad_groups > 0).then_some(padded_heads),
        orig_vocab,
        padded_vocab,
    )?;
    let total_disk: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();

    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch.to_string(),
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes: total_disk,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: true,
        has_dflash2: false,
    })
}
