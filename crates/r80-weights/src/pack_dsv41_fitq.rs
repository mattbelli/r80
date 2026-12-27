// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Thin DeepSeek-V4.1 adapter over model-agnostic `pack_fitq` & `pad_for_tp`.

use std::fs;
use std::path::Path;

use anyhow::Result;
use serde_json::{Value, json};

use crate::pack_dsv41_layers::PreparedShardedEntry;
use crate::pack_fitq::{FitqLayerSpec, emit_fitq_experts_generic, has_fitq_experts};
use crate::pack_qwen4_aux::{packer_threads, parallel_bytes_to_fp16_with_threads, row_slice_bytes};
use crate::pad_for_tp::{pad_grouped_heads_for_tp, pad_vocab_for_tp};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_bf16_raw, bytes_to_f32_raw};

pub(crate) fn layer_is_fitq(store: &RawSafetensorsStore, lp: &str) -> bool {
    has_fitq_experts(store, &format!("{lp}.ffn.experts"))
}

pub(crate) fn emit_fitq_experts_streaming(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    lp: &str,
    num_experts: usize,
    layer_idx: usize,
    checksum: bool,
) -> Result<()> {
    let pref = format!("{lp}.ffn.experts");
    emit_fitq_experts_generic(
        writers,
        store,
        &FitqLayerSpec {
            src_experts_prefix: &pref,
            dst_experts_prefix: &pref,
            num_experts,
            layer_idx,
            checksum,
        },
    )
}

/// Returns padded head count (`64 -> 72` at TP=3, i.e. 8 -> 9 groups of 8 heads).
pub(crate) fn dsv41_padded_heads(heads: usize, tp: usize) -> Result<(usize, usize)> {
    pad_grouped_heads_for_tp(heads, 8, tp)
}

/// Pads `vocab` up to `lcm(64, tp)` (`129280 -> 129408` at TP=3).
pub(crate) fn dsv41_padded_vocab(vocab: usize, tp: usize) -> usize {
    pad_vocab_for_tp(vocab, 64, tp)
}

/// Column-parallel FP8 block-32 linear with last-group duplication for TP=3 (8 -> 9 groups).
pub(crate) fn prepare_v41_fp8_col_tp3_dup(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
    orig_groups: usize,
    pad_groups: usize,
    tp: usize,
) -> Result<[PreparedShardedEntry; 2]> {
    let wk = format!("{hf_prefix}.weight");
    let sk = if store.has(&format!("{hf_prefix}.scale")) {
        format!("{hf_prefix}.scale")
    } else {
        format!("{hf_prefix}.weight_scale_inv")
    };
    let wm = store
        .meta(&wk)
        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
    let sm = store
        .meta(&sk)
        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
    let w_raw = store.read_tensor(&wk)?;
    let s_raw = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?;
    let total_groups = orig_groups + pad_groups;
    let w_grp_rows = wm.shape[0] / orig_groups;
    let s_grp_rows = sm.shape[0] / orig_groups;
    let w_row_b = wm.shape[1] * wm.dtype.elem_bytes();
    let s_row_b = sm.shape[1] * 4;
    let mut w_pad = Vec::with_capacity(total_groups * w_grp_rows * w_row_b);
    w_pad.extend_from_slice(&w_raw);
    let last_w = &w_raw[(orig_groups - 1) * w_grp_rows * w_row_b..];
    for _ in 0..pad_groups {
        w_pad.extend_from_slice(last_w);
    }
    let mut s_pad = Vec::with_capacity(total_groups * s_grp_rows * s_row_b);
    s_pad.extend_from_slice(&s_raw);
    let last_s = &s_raw[(orig_groups - 1) * s_grp_rows * s_row_b..];
    for _ in 0..pad_groups {
        s_pad.extend_from_slice(last_s);
    }
    let w_pad_rows = total_groups * w_grp_rows;
    let s_pad_rows = total_groups * s_grp_rows;
    let (wc, sc) = (w_pad_rows / tp, s_pad_rows / tp);
    let w_shape = vec![w_pad_rows, wm.shape[1]];
    let s_shape = vec![s_pad_rows, sm.shape[1]];
    let mut wr = Vec::with_capacity(tp);
    let mut sr = Vec::with_capacity(tp);
    for r in 0..tp {
        wr.push(row_slice_bytes(&w_pad, &w_shape, wm.dtype.elem_bytes(), r * wc, wc)?.to_vec());
        sr.push(row_slice_bytes(&s_pad, &s_shape, 4, r * sc, sc)?.to_vec());
    }
    Ok([
        PreparedShardedEntry {
            name: format!("{canon_prefix}.weight"),
            dtype: wm.dtype.onecw_name(),
            layout: "fp8_block32",
            shape: vec![wc as i64, wm.shape[1] as i64],
            per_rank: wr,
        },
        PreparedShardedEntry {
            name: format!("{canon_prefix}.weight_scale_inv"),
            dtype: "fp32",
            layout: "row_major",
            shape: vec![sc as i64, sm.shape[1] as i64],
            per_rank: sr,
        },
    ])
}

/// Row-parallel FP8 block-32 linear with zero-padded columns & 1.0f scales for TP=3 (`wo_b`).
pub(crate) fn prepare_v41_fp8_row_tp3_zero(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
    orig_groups: usize,
    pad_groups: usize,
    tp: usize,
) -> Result<[PreparedShardedEntry; 2]> {
    let wk = format!("{hf_prefix}.weight");
    let sk = if store.has(&format!("{hf_prefix}.scale")) {
        format!("{hf_prefix}.scale")
    } else {
        format!("{hf_prefix}.weight_scale_inv")
    };
    let wm = store
        .meta(&wk)
        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
    let sm = store
        .meta(&sk)
        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
    let w_raw = store.read_tensor(&wk)?;
    let s_raw = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?;
    let total_groups = orig_groups + pad_groups;
    let (w_rows, w_cols, w_eb) = (wm.shape[0], wm.shape[1], wm.dtype.elem_bytes());
    let wc = ((w_cols / orig_groups) * total_groups) / tp;
    let (s_rows, s_cols) = (sm.shape[0], sm.shape[1]);
    let sc = ((s_cols / orig_groups) * total_groups) / tp;
    let one_f32 = 1.0f32.to_le_bytes();

    let mut wr: Vec<Vec<u8>> = (0..tp).map(|_| vec![0u8; w_rows * wc * w_eb]).collect();
    for row in 0..w_rows {
        let src = &w_raw[row * w_cols * w_eb..(row + 1) * w_cols * w_eb];
        for (r, dst_r) in wr.iter_mut().enumerate() {
            let c0 = r * wc;
            let c1 = (c0 + wc).min(w_cols);
            if c0 < c1 {
                let n_b = (c1 - c0) * w_eb;
                let dst0 = row * wc * w_eb;
                dst_r[dst0..dst0 + n_b].copy_from_slice(&src[c0 * w_eb..c1 * w_eb]);
            }
        }
    }
    let mut sr: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(s_rows * sc * 4))
        .collect();
    for row in 0..s_rows {
        let src = &s_raw[row * s_cols * 4..(row + 1) * s_cols * 4];
        for (r, dst_r) in sr.iter_mut().enumerate() {
            let c0 = r * sc;
            for c in c0..(c0 + sc) {
                if c < s_cols {
                    dst_r.extend_from_slice(&src[c * 4..(c + 1) * 4]);
                } else {
                    dst_r.extend_from_slice(&one_f32);
                }
            }
        }
    }
    Ok([
        PreparedShardedEntry {
            name: format!("{canon_prefix}.weight"),
            dtype: wm.dtype.onecw_name(),
            layout: "fp8_block32",
            shape: vec![w_rows as i64, wc as i64],
            per_rank: wr,
        },
        PreparedShardedEntry {
            name: format!("{canon_prefix}.weight_scale_inv"),
            dtype: "fp32",
            layout: "row_major",
            shape: vec![s_rows as i64, sc as i64],
            per_rank: sr,
        },
    ])
}

/// Duplicates the last attention head group on `attn_sink` for TP=3 (`64 -> 72`).
pub(crate) fn prepare_v41_sink_sharded(
    store: &RawSafetensorsStore,
    src_key: &str,
    dst_name: String,
    tp: usize,
) -> Result<PreparedShardedEntry> {
    let m = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let orig = m.shape[0];
    let (padded, pad_groups) = dsv41_padded_heads(orig, tp)?;
    let raw_f32 = bytes_to_f32_raw(m.dtype, &store.read_tensor(src_key)?)?;
    let mut full = Vec::with_capacity(padded * 4);
    full.extend_from_slice(&raw_f32);
    if pad_groups > 0 {
        let last = &raw_f32[raw_f32.len() - 8 * 4..];
        for _ in 0..pad_groups {
            full.extend_from_slice(last);
        }
    }
    let chunk = padded / tp;
    let per_rank = (0..tp)
        .map(|r| full[r * chunk * 4..(r + 1) * chunk * 4].to_vec())
        .collect();
    Ok(PreparedShardedEntry {
        name: dst_name,
        dtype: "fp32",
        layout: "row_major",
        shape: vec![chunk as i64],
        per_rank,
    })
}

/// Shards `[vocab, cols]` head weight across `tp`, zero-padding rows when `!vocab.is_multiple_of(tp)`.
pub(crate) fn prepare_v41_vocab_head_sharded(
    store: &RawSafetensorsStore,
    src_key: &str,
    dst_name: &str,
    out_bf16: bool,
    tp: usize,
) -> Result<(PreparedShardedEntry, usize, usize)> {
    let hm = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let (orig_vocab, cols) = (hm.shape[0], hm.shape[1]);
    let padded_vocab = dsv41_padded_vocab(orig_vocab, tp);
    let vc = padded_vocab / tp;
    let h_raw = store.read_tensor(src_key)?;
    let h_eb = hm.dtype.elem_bytes();
    let sub_threads = (packer_threads() / tp).max(1);
    let per_rank: Vec<Vec<u8>> = std::thread::scope(|s| -> Result<Vec<Vec<u8>>> {
        let mut handles = Vec::with_capacity(tp);
        for r in 0..tp {
            let r0 = r * vc;
            let valid = (r0 + vc).min(orig_vocab).saturating_sub(r0);
            let dt = hm.dtype;
            let sl = if valid > 0 {
                row_slice_bytes(&h_raw, &hm.shape, h_eb, r0, valid)?
            } else {
                &[]
            };
            handles.push(s.spawn(move || -> Result<Vec<u8>> {
                let mut conv = if valid == 0 {
                    Vec::new()
                } else if out_bf16 {
                    bytes_to_bf16_raw(dt, sl)?
                } else {
                    parallel_bytes_to_fp16_with_threads(dt, sl, sub_threads)?
                };
                if valid < vc {
                    conv.resize(vc * cols * 2, 0u8);
                }
                Ok(conv)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| anyhow::anyhow!("v41 vocab head worker panicked"))?
            })
            .collect()
    })?;
    Ok((
        PreparedShardedEntry {
            name: dst_name.to_string(),
            dtype: if out_bf16 { "bf16" } else { "fp16" },
            layout: "row_major",
            shape: vec![vc as i64, cols as i64],
            per_rank,
        },
        orig_vocab,
        padded_vocab,
    ))
}

/// Patches packed `config.json` with padded head & vocab counts (preserving `unpadded_vocab_size`).
pub(crate) fn patch_dsv41_padded_config(
    out_dir: &Path,
    padded_heads: Option<usize>,
    orig_vocab: usize,
    padded_vocab: usize,
) -> Result<()> {
    if padded_heads.is_none() && padded_vocab == orig_vocab {
        return Ok(());
    }
    let cfg_path = out_dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(());
    }
    let mut root: Value = serde_json::from_str(&fs::read_to_string(&cfg_path)?)?;
    let target = if root.get("text_config").is_some_and(Value::is_object) {
        root.get_mut("text_config")
    } else {
        Some(&mut root)
    };
    if let Some(obj) = target.and_then(Value::as_object_mut) {
        if let Some(h) = padded_heads {
            obj.insert("num_attention_heads".to_string(), json!(h));
        }
        if padded_vocab > orig_vocab {
            obj.insert("vocab_size".to_string(), json!(padded_vocab));
            obj.insert("unpadded_vocab_size".to_string(), json!(orig_vocab));
        }
    }
    fs::write(&cfg_path, serde_json::to_vec_pretty(&root)?)?;
    Ok(())
}
