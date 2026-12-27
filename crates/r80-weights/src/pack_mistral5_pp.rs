// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Mistral 5 PP=2 block-boundary partitioning & TP=3 zero-padding helpers.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::pack_dsv41_layers::write_sharded_entries_parallel;
use crate::pack_mistral5::layer_has_any_weights;
use crate::pack_mistral5_layers::{prepare_sharded_linear_fp16_padded, prepare_sharded_linear_sm8};
use crate::pack_qwen4_aux::packer_threads;
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::StreamingOnecwWriter;

/// Contiguous Mistral 5 pipeline stage span aligned strictly to hybrid block boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Mistral5StageSpan {
    pub(crate) total_blocks: usize,
    pub(crate) start_block: usize,
    pub(crate) end_block: usize,
    pub(crate) start_sublayer: usize,
    pub(crate) end_sublayer: usize,
    pub(crate) block_counts: Vec<usize>,
}

/// Identifies contiguous hybrid blocks `[start_sublayer..end_sublayer)` in `0..num_layers`.
/// Every mixer sublayer (`attention.*`) starts a block and owns any immediately following
/// standalone dense FFN sublayer (`ffn.*` without `attention.*`) or empty folded `'E'` slot.
pub(crate) fn detect_mistral5_block_spans(
    store: &RawSafetensorsStore,
    num_layers: usize,
) -> Vec<(usize, usize)> {
    let mut starts = Vec::new();
    for i in 0..num_layers {
        let lp = format!("layers.{i}");
        let has_attn = store.has(&format!("{lp}.attention.wq.weight"))
            || store.has(&format!("{lp}.attention.w_beta.weight"))
            || store.has(&format!("{lp}.attention_norm.weight"));
        if has_attn {
            starts.push(i);
        }
    }
    if starts.is_empty() {
        return (0..num_layers)
            .filter(|&i| layer_has_any_weights(store, &format!("layers.{i}")))
            .map(|i| (i, i + 1))
            .collect();
    }
    let mut spans = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let s = starts[idx];
        let e = if idx + 1 < starts.len() {
            starts[idx + 1]
        } else {
            num_layers
        };
        spans.push((s, e));
    }
    spans
}

/// Computes block-aligned `(start_block..end_block, start_sublayer..end_sublayer)` for a PP stage.
pub(crate) fn compute_mistral5_stage_span(
    block_spans: &[(usize, usize)],
    num_layers: usize,
    pp_size: usize,
    pp_stage: usize,
    layer_split: Option<&str>,
) -> Result<Mistral5StageSpan> {
    if pp_size == 0 || pp_stage >= pp_size {
        bail!("invalid Mistral 5 pp_size={pp_size}, pp_stage={pp_stage}");
    }
    let total_blocks = block_spans.len();
    if pp_size == 1 {
        return Ok(Mistral5StageSpan {
            total_blocks,
            start_block: 0,
            end_block: total_blocks,
            start_sublayer: 0,
            end_sublayer: num_layers,
            block_counts: vec![total_blocks],
        });
    }
    if total_blocks < pp_size {
        bail!("Mistral 5 has only {total_blocks} hybrid blocks, cannot split across pp={pp_size}");
    }
    let block_counts = if let Some(raw) = layer_split.map(str::trim).filter(|s| !s.is_empty()) {
        let mut parsed = Vec::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let v = tok
                .parse::<usize>()
                .with_context(|| format!("invalid Mistral 5 --layer-split entry '{tok}'"))?;
            if v == 0 {
                bail!("Mistral 5 --layer-split '{raw}' must use positive integers");
            }
            parsed.push(v);
        }
        if parsed.len() != pp_size {
            bail!(
                "Mistral 5 --layer-split '{raw}' has {} entries, expected pp_size={pp_size}",
                parsed.len()
            );
        }
        let sum: usize = parsed.iter().sum();
        if sum == total_blocks {
            parsed
        } else if sum == num_layers {
            // Convert sublayer counts to block counts, verifying every cut lands on a block start.
            let mut counts = Vec::with_capacity(pp_size);
            let mut sub_cursor = 0usize;
            let mut blk_cursor = 0usize;
            for &sub_cnt in &parsed {
                let target_end = sub_cursor + sub_cnt;
                let mut cnt = 0usize;
                while blk_cursor < total_blocks && block_spans[blk_cursor].1 <= target_end {
                    blk_cursor += 1;
                    cnt += 1;
                }
                let actual_end = if blk_cursor == 0 {
                    0
                } else {
                    block_spans[blk_cursor - 1].1
                };
                if cnt == 0 || actual_end != target_end {
                    bail!(
                        "Mistral 5 --layer-split '{raw}' splits mid-block at sublayer {target_end}"
                    );
                }
                counts.push(cnt);
                sub_cursor = target_end;
            }
            counts
        } else {
            bail!(
                "Mistral 5 --layer-split '{raw}' sums to {sum}, expected {total_blocks} blocks \
                 (or {num_layers} sublayers)"
            );
        }
    } else {
        let base = total_blocks / pp_size;
        let rem = total_blocks % pp_size;
        (0..pp_size).map(|s| base + usize::from(s < rem)).collect()
    };

    let start_block: usize = block_counts[..pp_stage].iter().sum();
    let end_block = start_block + block_counts[pp_stage];
    let start_sublayer = block_spans[start_block].0;
    let end_sublayer = block_spans[end_block - 1].1;
    Ok(Mistral5StageSpan {
        total_blocks,
        start_block,
        end_block,
        start_sublayer,
        end_sublayer,
        block_counts,
    })
}

pub(crate) use crate::pad_for_tp::{
    pad_2d_bytes, pad_dim_for_tp as tp3_pad_dim, pad_householder_heads as pad_gdp_hh_bytes,
};

/// Patches normalized Mistral 5 `config.json` with TP=3 padded dimensions while preserving
/// `unpadded_vocab_size` so the runtime masks padded vocab logits.
pub(crate) fn patch_mistral5_tp3_config(cfg: &mut Value, tp: usize) {
    if tp != 3 {
        return;
    }
    let Some(obj) = cfg.as_object_mut() else {
        return;
    };
    let get_u = |o: &serde_json::Map<String, Value>, k: &str| {
        o.get(k).and_then(Value::as_u64).map(|x| x as usize)
    };
    if let Some(nh) = get_u(obj, "num_attention_heads") {
        let p = tp3_pad_dim(nh, 1, tp);
        if p != nh {
            obj.insert("num_attention_heads".into(), json!(p));
        }
    }
    for k in ["linear_num_key_heads", "linear_num_value_heads"] {
        if let Some(h) = get_u(obj, k) {
            let p = tp3_pad_dim(h, 1, tp);
            if p != h {
                obj.insert(k.into(), json!(p));
            }
        }
    }
    if let Some(inter) = get_u(obj, "intermediate_size") {
        let p = tp3_pad_dim(inter, 64, tp);
        if p != inter {
            obj.insert("intermediate_size".into(), json!(p));
        }
    }
    for k in ["moe_intermediate_size", "shared_expert_intermediate_size"] {
        if let Some(m) = get_u(obj, k) {
            let p = tp3_pad_dim(m, 64, tp);
            if p != m {
                obj.insert(k.into(), json!(p));
            }
        }
    }
    if let Some(map) = obj
        .get_mut("moe_intermediate_size_per_layer")
        .and_then(Value::as_object_mut)
    {
        for v in map.values_mut() {
            if let Some(w) = v.as_u64() {
                let p = tp3_pad_dim(w as usize, 64, tp);
                if p != w as usize {
                    *v = json!(p);
                }
            }
        }
    }
    if let Some(v) = get_u(obj, "vocab_size") {
        let p = tp3_pad_dim(v, 64, tp);
        if p != v {
            obj.insert("vocab_size".into(), json!(p));
            obj.insert("unpadded_vocab_size".into(), json!(v));
        }
    }
}

pub(crate) fn emit_mistral5_sharded_vocab(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    dst_prefix: &str,
    checksum: bool,
) -> Result<()> {
    let pref = src_key.strip_suffix(".weight").unwrap_or(src_key);
    let entries = prepare_sharded_linear_fp16_padded(
        store,
        pref,
        dst_prefix,
        0,
        writers.len(),
        64,
        packer_threads(),
    )?;
    write_sharded_entries_parallel(writers, &entries, checksum)?;
    store.release_shard(src_key);
    Ok(())
}

pub(crate) fn emit_mistral5_sharded_lm_head_sm8(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    checksum: bool,
) -> Result<()> {
    let pref = src_key.strip_suffix(".weight").unwrap_or(src_key);
    let entries = prepare_sharded_linear_sm8(
        store,
        pref,
        "lm_head",
        0,
        writers.len(),
        2,
        packer_threads(),
    )?;
    write_sharded_entries_parallel(writers, &entries, checksum)?;
    store.release_shard(src_key);
    Ok(())
}

pub(crate) fn write_mistral5_config_and_meta(
    out_dir: &Path,
    normalized_config: Option<&Value>,
    tp: usize,
    pp: usize,
    meta_json: &Value,
) -> Result<()> {
    if let Some(norm_cfg) = normalized_config {
        fs::write(
            out_dir.join("config.json"),
            serde_json::to_vec_pretty(norm_cfg)?,
        )?;
    } else if tp == 3 && out_dir.join("config.json").is_file() {
        let raw = fs::read_to_string(out_dir.join("config.json"))?;
        let mut cfg_val: Value = serde_json::from_str(&raw)?;
        patch_mistral5_tp3_config(&mut cfg_val, tp);
        fs::write(
            out_dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg_val)?,
        )?;
    }
    let meta_bytes = serde_json::to_vec_pretty(meta_json)?;
    fs::write(out_dir.join("pack_meta.json"), &meta_bytes)?;
    if pp > 1 {
        fs::write(out_dir.join("stage_info.json"), &meta_bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral5_tp3_padded_dims_match_nemochonk_flash() {
        assert_eq!(tp3_pad_dim(32, 1, 3), 33);
        assert_eq!(tp3_pad_dim(40, 1, 3), 42);
        assert_eq!(tp3_pad_dim(22_528, 64, 3), 22_656);
        assert_eq!(tp3_pad_dim(7_168, 64, 3), 7_296);
        assert_eq!(tp3_pad_dim(262_144, 64, 3), 262_272);
        // Verify exact per-rank divisibility.
        assert_eq!(22_656 / 3, 7_552);
        assert_eq!(7_552 % 64, 0);
        assert_eq!(7_296 / 3, 2_432);
        assert_eq!(262_272 / 3, 87_424);
        assert_eq!(2_432 % 64, 0);
        assert_eq!(87_424 % 64, 0);
    }

    #[test]
    fn mistral5_pp2_block_boundary_split_never_cuts_mid_block() {
        // Synthetic 47-block / 92-sublayer pattern: 45 two-sublayer blocks + 2 one-sublayer blocks.
        let mut spans = Vec::new();
        let mut cur = 0usize;
        for b in 0..47 {
            let len = if b == 2 || b == 46 { 1 } else { 2 };
            spans.push((cur, cur + len));
            cur += len;
        }
        assert_eq!(cur, 92);
        let s0 = compute_mistral5_stage_span(&spans, 92, 2, 0, None).unwrap();
        let s1 = compute_mistral5_stage_span(&spans, 92, 2, 1, None).unwrap();
        assert_eq!(s0.block_counts, vec![24, 23]);
        assert_eq!((s0.start_block, s0.end_block), (0, 24));
        assert_eq!((s1.start_block, s1.end_block), (24, 47));
        assert_eq!(s0.end_sublayer, s1.start_sublayer);
        assert_eq!(s1.end_sublayer, 92);
        // Reject mid-block sublayer split (sublayer 1 splits block 0 = [0..2)).
        assert!(compute_mistral5_stage_span(&spans, 92, 2, 0, Some("1,91")).is_err());
    }
}
