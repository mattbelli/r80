// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Pure-Rust Mistral 5 (NemoChonk) FITQ 1.0 (t3) 2-matrix Clamped-ReLU^2
// variable-width I_e `.1cw` packer (`fitq_t3/manifest.json` + `layer_*.bin`).
// Contract: `notes/ml5-fitq-t3-abi.md` sections 1.1 - 1.4. Pure safe Rust (zero unsafe).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::format::align_up;
use crate::gguf_dequant::f16_to_f32;
use crate::pack_fitq::parse_fitq_code;
use crate::pack_qwen4_aux::{packer_threads, write_ranks_parallel};
use crate::stream_writer::StreamingOnecwWriter;

/// Byte alignment of every array start inside `.experts.fitq_relu2.pool`.
pub(crate) const FITQ_RELU2_POOL_ALIGN: usize = 256;
/// Fixed size in bytes of one serialized `OnecatFitqRelu2Expert` record.
pub(crate) const FITQ_RELU2_EXPERT_RECORD_BYTES: usize = 64;
/// `.meta` schema version (`notes/ml5-fitq-t3-abi.md` section 1.4).
pub(crate) const FITQ_RELU2_META_VERSION: i32 = 1;

const EXPECTED_FORMAT: &str = "ml5_fitq_v1";
const EXPECTED_ROT_IN: usize = 128;
const EXPECTED_ROT_MID: usize = 64;
const EXPECTED_ROT_OUT: usize = 128;
const TILE_DIM: usize = 16;

#[derive(Debug, Deserialize)]
struct RawManifest {
    format: String,
    #[serde(default)]
    clamp_scale: Option<f32>,
    #[serde(default)]
    rot_in: Option<usize>,
    #[serde(default)]
    rot_mid: Option<usize>,
    #[serde(default)]
    rot_out: Option<usize>,
    layers: HashMap<String, RawLayerManifest>,
}

#[derive(Debug, Deserialize)]
struct RawLayerManifest {
    file: String,
    ck_prefix: String,
    n_experts: usize,
    hidden_size: usize,
    shared_w1_rot_in: usize,
    shared_w1_sign_in_off: u64,
    experts: Vec<RawExpertManifest>,
}

#[derive(Debug, Deserialize)]
struct RawExpertManifest {
    e: usize,
    #[serde(rename = "I")]
    inter: usize,
    #[serde(default)]
    file: Option<String>,
    w1_code: String,
    w2_code: String,
    w1_unit: f32,
    w2_unit: f32,
    rot_w1_out: usize,
    rot_w2_in: usize,
    rot_w2_out: usize,
    w1_off: u64,
    w1_srow_off: u64,
    w1_osign_off: u64,
    w2_off: u64,
    w2_srow_off: u64,
    w2_isign_off: u64,
    w2_osign_off: u64,
}

/// Validated `fitq_t3/manifest.json` indexed by checkpoint sublayer prefix (`layers.5`, `mtp_layers.0`).
#[derive(Debug)]
pub(crate) struct Mistral5FitqManifest {
    fitq_dir: PathBuf,
    clamp_scale: f32,
    by_ck_prefix: HashMap<String, RawLayerManifest>,
}

impl Mistral5FitqManifest {
    /// Loads `<model_dir>/fitq_t3/manifest.json` if present; returns `Ok(None)` if absent.
    pub(crate) fn load_opt(model_dir: &Path) -> Result<Option<Self>> {
        let fitq_dir = model_dir.join("fitq_t3");
        let manifest_path = fitq_dir.join("manifest.json");
        if !manifest_path.is_file() {
            return Ok(None);
        }
        Self::load_from_file(&manifest_path).map(Some)
    }

    /// Loads and validates a `fitq_t3/manifest.json` file.
    pub(crate) fn load_from_file(manifest_path: &Path) -> Result<Self> {
        let fitq_dir = manifest_path
            .parent()
            .ok_or_else(|| {
                anyhow::anyhow!("manifest path '{}' has no parent", manifest_path.display())
            })?
            .to_path_buf();
        let raw = fs::read_to_string(manifest_path)
            .with_context(|| format!("failed to read '{}'", manifest_path.display()))?;
        let parsed: RawManifest = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse '{}'", manifest_path.display()))?;

        ensure!(
            parsed.format == EXPECTED_FORMAT,
            "unsupported FITQ manifest format '{}' (expected '{EXPECTED_FORMAT}')",
            parsed.format
        );
        if let Some(r) = parsed.rot_in {
            ensure!(
                r == EXPECTED_ROT_IN,
                "unsupported FITQ rot_in={r} (expected {EXPECTED_ROT_IN})"
            );
        }
        if let Some(r) = parsed.rot_mid {
            ensure!(
                r == EXPECTED_ROT_MID,
                "unsupported FITQ rot_mid={r} (expected {EXPECTED_ROT_MID})"
            );
        }
        if let Some(r) = parsed.rot_out {
            ensure!(
                r == EXPECTED_ROT_OUT,
                "unsupported FITQ rot_out={r} (expected {EXPECTED_ROT_OUT})"
            );
        }
        let clamp_scale = parsed.clamp_scale.unwrap_or(16.0);
        ensure!(
            clamp_scale.is_finite() && clamp_scale >= 0.0,
            "invalid FITQ clamp_scale={clamp_scale}"
        );

        let mut by_ck_prefix = HashMap::with_capacity(parsed.layers.len());
        for (lkey, layer) in parsed.layers {
            ensure!(
                layer.n_experts > 0 && layer.experts.len() == layer.n_experts,
                "FITQ layer '{lkey}': experts len {} != n_experts {}",
                layer.experts.len(),
                layer.n_experts
            );
            ensure!(
                layer.hidden_size > 0
                    && layer.hidden_size.is_multiple_of(EXPECTED_ROT_IN)
                    && layer.hidden_size.is_multiple_of(32),
                "FITQ layer '{lkey}': hidden_size={} must be positive multiple of 128",
                layer.hidden_size
            );
            ensure!(
                layer.shared_w1_rot_in == EXPECTED_ROT_IN,
                "FITQ layer '{lkey}': shared_w1_rot_in={} != {EXPECTED_ROT_IN}",
                layer.shared_w1_rot_in
            );
            if by_ck_prefix
                .insert(layer.ck_prefix.clone(), layer)
                .is_some()
            {
                bail!("FITQ manifest has duplicate ck_prefix for layer '{lkey}'");
            }
        }

        Ok(Self {
            fitq_dir,
            clamp_scale,
            by_ck_prefix,
        })
    }

    pub(crate) fn has_layer(&self, src_lp: &str) -> bool {
        self.layer_for(src_lp).is_some()
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.by_ck_prefix.len()
    }

    fn layer_for(&self, src_lp: &str) -> Option<&RawLayerManifest> {
        self.by_ck_prefix.get(src_lp).or_else(|| {
            src_lp
                .strip_prefix("mtp.layers.")
                .and_then(|rest| self.by_ck_prefix.get(&format!("mtp_layers.{rest}")))
        })
    }

    fn resolve_bin_path(&self, rel_or_abs: &str) -> PathBuf {
        let p = Path::new(rel_or_abs);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.fitq_dir.join(p)
        }
    }
}

/// Computes the 64-aligned `(i_start, i_loc)` slice of `i_full` for rank `r` of `tp`.
/// When `i_full % (tp * 64) == 0` (e.g. `I % 128 == 0` at `tp=2`), every rank gets `I / tp`.
/// For uneven `tp` (e.g. `tp=3`), partitions 64-neuron blocks evenly with leading ranks taking +64.
pub(crate) fn fitq_rank_inter_slice(i_full: usize, r: usize, tp: usize) -> Result<(usize, usize)> {
    ensure!(tp > 0 && r < tp, "invalid rank {r} for tp={tp}");
    ensure!(
        i_full.is_multiple_of(EXPECTED_ROT_MID),
        "FITQ expert I={i_full} must be divisible by rot_mid={EXPECTED_ROT_MID}"
    );
    let blocks64 = i_full / EXPECTED_ROT_MID;
    let base = blocks64 / tp;
    let rem = blocks64 % tp;
    let r_blocks = base + usize::from(r < rem);
    let start_blocks = r * base + r.min(rem);
    Ok((start_blocks * EXPECTED_ROT_MID, r_blocks * EXPECTED_ROT_MID))
}

/// Validates every FP16 `srow` entry is strictly positive and finite, then folds `osign` bit `i`
/// (LSB-first across `u32` words: bit 1 = multiply by -1) into IEEE 754 FP16 sign bit 15.
fn fold_srow_osign_fp16(
    srow_bytes: &[u8],
    osign_bytes: &[u8],
    start_idx: usize,
    count: usize,
    label: &str,
) -> Result<Vec<u8>> {
    ensure!(
        srow_bytes.len() == count * 2,
        "{label}: srow bytes {} != expected {}",
        srow_bytes.len(),
        count * 2
    );
    let needed_sign_bytes = (start_idx + count).div_ceil(8);
    ensure!(
        osign_bytes.len() >= needed_sign_bytes,
        "{label}: osign bytes {} < required {needed_sign_bytes}",
        osign_bytes.len()
    );
    let mut out = Vec::with_capacity(count * 2);
    for local_i in 0..count {
        let bits = u16::from_le_bytes([srow_bytes[local_i * 2], srow_bytes[local_i * 2 + 1]]);
        let val = f16_to_f32(bits);
        if (bits & 0x8000) != 0 || !val.is_finite() || val <= 0.0 {
            bail!(
                "{label}[{}]: invalid FITQ srow fp16=0x{bits:04x} ({val}); must be finite and > 0",
                start_idx + local_i
            );
        }
        let global_i = start_idx + local_i;
        let is_neg = ((osign_bytes[global_i >> 3] >> (global_i & 7)) & 1) != 0;
        let folded = if is_neg { bits | 0x8000 } else { bits };
        out.extend_from_slice(&folded.to_le_bytes());
    }
    Ok(out)
}

fn read_exact_at(file: &mut File, offset: u64, len: usize, label: &str) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    file.seek(SeekFrom::Start(offset))
        .with_context(|| format!("{label}: seek to {offset} failed"))?;
    file.read_exact(&mut buf)
        .with_context(|| format!("{label}: read {len} bytes at {offset} failed"))?;
    Ok(buf)
}

fn push_aligned_256(pool: &mut Vec<u8>, data: &[u8]) -> i64 {
    let aligned = align_up(pool.len() as u64, FITQ_RELU2_POOL_ALIGN as u64) as usize;
    if aligned > pool.len() {
        pool.resize(aligned, 0);
    }
    let off = pool.len() as i64;
    pool.extend_from_slice(data);
    off
}

#[allow(clippy::too_many_arguments)]
fn append_expert_record(
    dst: &mut Vec<u8>,
    w1_off: i64,
    w2_off: i64,
    w1_svh_off: i64,
    w2_svh_off: i64,
    w2_isign_off: i64,
    inter: i32,
    w1_unit: f32,
    w2_unit: f32,
) {
    dst.extend_from_slice(&w1_off.to_le_bytes());
    dst.extend_from_slice(&w2_off.to_le_bytes());
    dst.extend_from_slice(&w1_svh_off.to_le_bytes());
    dst.extend_from_slice(&w2_svh_off.to_le_bytes());
    dst.extend_from_slice(&w2_isign_off.to_le_bytes());
    dst.extend_from_slice(&inter.to_le_bytes());
    dst.extend_from_slice(&w1_unit.to_le_bytes());
    dst.extend_from_slice(&w2_unit.to_le_bytes());
    dst.extend_from_slice(&[0u8; 12]); // reserved[3] = {0, 0, 0}
}

#[derive(Debug)]
struct PackedRankFitqLayer {
    pool: Vec<u8>,
    experts: Vec<u8>,
    meta_bytes: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn build_rank_fitq_layer(
    manifest: &Mistral5FitqManifest,
    layer: &RawLayerManifest,
    tp_rank: usize,
    tp_size: usize,
    w1_code_id: i32,
    w2_code_id: i32,
    w1_tile_bytes: usize,
    w2_tile_bytes: usize,
) -> Result<PackedRankFitqLayer> {
    let d = layer.hidden_size;
    let d_tiles = d / TILE_DIM;
    let w1_row_tile_bytes = d_tiles * w1_tile_bytes;
    let n_experts = layer.n_experts;

    // Pre-size pool from manifest metadata to avoid reallocations.
    let mut est_pool = 0usize;
    for ex in &layer.experts {
        let (_, i_loc) = fitq_rank_inter_slice(ex.inter, tp_rank, tp_size)?;
        let w1_b = (i_loc / TILE_DIM) * w1_row_tile_bytes;
        let w2_b = d_tiles * (i_loc / TILE_DIM) * w2_tile_bytes;
        est_pool += w1_b + w2_b + i_loc * 2 + d * 2 + (i_loc / 32) * 4 + 5 * FITQ_RELU2_POOL_ALIGN;
    }

    let mut pool = Vec::with_capacity(est_pool);
    let mut experts_buf = Vec::with_capacity(n_experts * FITQ_RELU2_EXPERT_RECORD_BYTES);
    let mut open_files: HashMap<PathBuf, File> = HashMap::new();
    let mut max_inter_on_rank = 0usize;

    for (idx, ex) in layer.experts.iter().enumerate() {
        ensure!(
            ex.e == idx,
            "FITQ layer '{}' expert index mismatch: ex.e={} != {idx}",
            layer.ck_prefix,
            ex.e
        );
        ensure!(
            ex.w1_code.eq_ignore_ascii_case("t3") && ex.w2_code.eq_ignore_ascii_case("t3"),
            "FITQ layer '{}' expert {idx}: unsupported codes w1='{}' w2='{}' (expected t3/t3)",
            layer.ck_prefix,
            ex.w1_code,
            ex.w2_code
        );
        ensure!(
            ex.rot_w1_out == EXPECTED_ROT_MID
                && ex.rot_w2_in == EXPECTED_ROT_MID
                && ex.rot_w2_out == EXPECTED_ROT_OUT,
            "FITQ layer '{}' expert {idx}: unsupported rotations ({}, {}, {}) (expected 64, 64, 128)",
            layer.ck_prefix,
            ex.rot_w1_out,
            ex.rot_w2_in,
            ex.rot_w2_out
        );
        ensure!(
            ex.w1_unit.is_finite()
                && ex.w1_unit > 0.0
                && ex.w2_unit.is_finite()
                && ex.w2_unit > 0.0,
            "FITQ layer '{}' expert {idx}: invalid units w1={} w2={}",
            layer.ck_prefix,
            ex.w1_unit,
            ex.w2_unit
        );

        let (i_start, i_loc) = fitq_rank_inter_slice(ex.inter, tp_rank, tp_size)?;
        max_inter_on_rank = max_inter_on_rank.max(i_loc);

        let bin_name = ex.file.as_deref().unwrap_or(&layer.file);
        let bin_path = manifest.resolve_bin_path(bin_name);
        if !open_files.contains_key(&bin_path) {
            let opened = File::open(&bin_path).with_context(|| {
                format!("failed to open FITQ layer bin '{}'", bin_path.display())
            })?;
            open_files.insert(bin_path.clone(), opened);
        }
        let f = open_files
            .get_mut(&bin_path)
            .ok_or_else(|| anyhow::anyhow!("FITQ file cache miss for '{}'", bin_path.display()))?;
        let tag = format!("{}[e={idx},r={tp_rank}]", layer.ck_prefix);

        // 1. w1: contiguous row-tile slice [i_start/16 .. (i_start+i_loc)/16]
        let w1_slice_off = ex.w1_off + ((i_start / TILE_DIM) * w1_row_tile_bytes) as u64;
        let w1_slice_len = (i_loc / TILE_DIM) * w1_row_tile_bytes;
        let w1_bytes = read_exact_at(f, w1_slice_off, w1_slice_len, &format!("{tag}.w1"))?;

        // 2. w2: D/16 tile rows, each row slicing [i_start/16 .. +i_loc/16]
        let full_w2_row_bytes = (ex.inter / TILE_DIM) * w2_tile_bytes;
        let loc_w2_row_bytes = (i_loc / TILE_DIM) * w2_tile_bytes;
        let w2_bytes = if tp_size == 1 && i_loc == ex.inter {
            read_exact_at(
                f,
                ex.w2_off,
                d_tiles * full_w2_row_bytes,
                &format!("{tag}.w2"),
            )?
        } else if i_loc == 0 {
            Vec::new()
        } else {
            let full_w2 = read_exact_at(
                f,
                ex.w2_off,
                d_tiles * full_w2_row_bytes,
                &format!("{tag}.w2"),
            )?;
            let col_off = (i_start / TILE_DIM) * w2_tile_bytes;
            let mut sliced = Vec::with_capacity(d_tiles * loc_w2_row_bytes);
            for dr in 0..d_tiles {
                let row_start = dr * full_w2_row_bytes + col_off;
                sliced.extend_from_slice(&full_w2[row_start..row_start + loc_w2_row_bytes]);
            }
            sliced
        };

        // 3. w1_svh: srow[i_start..i_start+i_loc] with osign folded into bit 15
        let w1_srow_raw = read_exact_at(
            f,
            ex.w1_srow_off + (i_start * 2) as u64,
            i_loc * 2,
            &format!("{tag}.w1_srow"),
        )?;
        let w1_osign_raw = read_exact_at(
            f,
            ex.w1_osign_off,
            (ex.inter / 32) * 4,
            &format!("{tag}.w1_osign"),
        )?;
        let w1_svh_bytes = fold_srow_osign_fp16(
            &w1_srow_raw,
            &w1_osign_raw,
            i_start,
            i_loc,
            &format!("{tag}.w1_srow"),
        )?;

        // 4. w2_svh: all D entries with osign folded into bit 15
        let w2_srow_raw = read_exact_at(f, ex.w2_srow_off, d * 2, &format!("{tag}.w2_srow"))?;
        let w2_osign_raw =
            read_exact_at(f, ex.w2_osign_off, (d / 32) * 4, &format!("{tag}.w2_osign"))?;
        let w2_svh_bytes =
            fold_srow_osign_fp16(&w2_srow_raw, &w2_osign_raw, 0, d, &format!("{tag}.w2_srow"))?;

        // 5. w2_isign: u32 words [i_start/32 .. (i_start+i_loc)/32]
        let w2_isign_bytes = read_exact_at(
            f,
            ex.w2_isign_off + ((i_start / 32) * 4) as u64,
            (i_loc / 32) * 4,
            &format!("{tag}.w2_isign"),
        )?;

        let w1_off = push_aligned_256(&mut pool, &w1_bytes);
        let w2_off = push_aligned_256(&mut pool, &w2_bytes);
        let w1_svh_off = push_aligned_256(&mut pool, &w1_svh_bytes);
        let w2_svh_off = push_aligned_256(&mut pool, &w2_svh_bytes);
        let w2_isign_off = push_aligned_256(&mut pool, &w2_isign_bytes);

        append_expert_record(
            &mut experts_buf,
            w1_off,
            w2_off,
            w1_svh_off,
            w2_svh_off,
            w2_isign_off,
            i_loc as i32,
            ex.w1_unit,
            ex.w2_unit,
        );
    }

    // Pad pool tail to 256 B alignment for clean arena layout.
    let final_pool_len = (align_up(pool.len() as u64, FITQ_RELU2_POOL_ALIGN as u64) as usize)
        .max(FITQ_RELU2_POOL_ALIGN);
    pool.resize(final_pool_len, 0);

    let meta_words: [i32; 16] = [
        FITQ_RELU2_META_VERSION,
        n_experts as i32,
        d as i32,
        max_inter_on_rank as i32,
        w1_code_id,
        w2_code_id,
        EXPECTED_ROT_IN as i32,
        EXPECTED_ROT_MID as i32,
        EXPECTED_ROT_MID as i32,
        EXPECTED_ROT_OUT as i32,
        manifest.clamp_scale.to_bits() as i32,
        0,
        0,
        0,
        0,
        0,
    ];
    let mut meta_bytes = Vec::with_capacity(64);
    for w in meta_words {
        meta_bytes.extend_from_slice(&w.to_le_bytes());
    }

    Ok(PackedRankFitqLayer {
        pool,
        experts: experts_buf,
        meta_bytes,
    })
}

/// Emits `{dst_lp}.experts.fitq_relu2.{pool,experts,w1_in_signs,meta}` for one Mistral 5 MoE layer
/// across all TP ranks in parallel.
pub(crate) fn emit_mistral5_fitq_relu2_layer(
    writers: &mut [StreamingOnecwWriter],
    manifest: &Mistral5FitqManifest,
    src_lp: &str,
    dst_lp: &str,
    checksum: bool,
) -> Result<()> {
    let layer = manifest.layer_for(src_lp).ok_or_else(|| {
        anyhow::anyhow!("FITQ manifest missing layer for checkpoint prefix '{src_lp}'")
    })?;
    let tp = writers.len();
    let d = layer.hidden_size;

    let first_ex = layer
        .experts
        .first()
        .ok_or_else(|| anyhow::anyhow!("FITQ layer '{src_lp}' has no experts"))?;
    let w1_meta = parse_fitq_code(&first_ex.w1_code)?;
    let w2_meta = parse_fitq_code(&first_ex.w2_code)?;
    ensure!(
        w1_meta.id == 2 && w2_meta.id == 2,
        "FITQ layer '{src_lp}': expected t3/t3 (code id 2), got {}/{}",
        w1_meta.id,
        w2_meta.id
    );

    let shared_path = manifest.resolve_bin_path(&layer.file);
    let mut shared_file = File::open(&shared_path)
        .with_context(|| format!("failed to open '{}'", shared_path.display()))?;
    let sign_words = d / 32;
    let w1_in_signs = read_exact_at(
        &mut shared_file,
        layer.shared_w1_sign_in_off,
        sign_words * 4,
        &format!("{src_lp}.shared_w1_sign_in"),
    )?;
    drop(shared_file);

    // Build per-rank pools in parallel (each rank reads only its slice).
    let per_rank: Vec<PackedRankFitqLayer> = if tp > 1 && packer_threads() > 1 {
        std::thread::scope(|s| -> Result<Vec<PackedRankFitqLayer>> {
            let handles: Vec<_> = (0..tp)
                .map(|r| {
                    s.spawn(move || {
                        build_rank_fitq_layer(
                            manifest,
                            layer,
                            r,
                            tp,
                            w1_meta.id,
                            w2_meta.id,
                            w1_meta.tile_bytes,
                            w2_meta.tile_bytes,
                        )
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(tp);
            for h in handles {
                out.push(
                    h.join()
                        .map_err(|_| anyhow::anyhow!("FITQ rank packer thread panicked"))??,
                );
            }
            Ok(out)
        })?
    } else {
        (0..tp)
            .map(|r| {
                build_rank_fitq_layer(
                    manifest,
                    layer,
                    r,
                    tp,
                    w1_meta.id,
                    w2_meta.id,
                    w1_meta.tile_bytes,
                    w2_meta.tile_bytes,
                )
            })
            .collect::<Result<Vec<_>>>()?
    };

    let prefix = format!("{dst_lp}.experts.fitq_relu2");
    let pool_name = format!("{prefix}.pool");
    let experts_name = format!("{prefix}.experts");
    let signs_name = format!("{prefix}.w1_in_signs");
    let meta_name = format!("{prefix}.meta");
    let n_experts = layer.n_experts as i64;
    let sign_words_i64 = sign_words as i64;

    write_ranks_parallel(writers, |r, w| {
        let rank_data = &per_rank[r];
        w.add_tensor(
            &pool_name,
            Some(&rank_data.pool),
            "uint8",
            "fitq_trellis",
            vec![rank_data.pool.len() as i64],
            rank_data.pool.len() as u64,
            false,
            1.0,
            checksum,
        )?;
        w.add_tensor(
            &experts_name,
            Some(&rank_data.experts),
            "uint8",
            "row_major",
            vec![n_experts, FITQ_RELU2_EXPERT_RECORD_BYTES as i64],
            rank_data.experts.len() as u64,
            false,
            1.0,
            checksum,
        )?;
        w.add_tensor(
            &signs_name,
            Some(&w1_in_signs),
            "int32",
            "row_major",
            vec![sign_words_i64],
            w1_in_signs.len() as u64,
            false,
            1.0,
            checksum,
        )?;
        w.add_tensor(
            &meta_name,
            Some(&rank_data.meta_bytes),
            "int32",
            "row_major",
            vec![16],
            rank_data.meta_bytes.len() as u64,
            false,
            1.0,
            checksum,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_dequant::f32_to_f16;
    use crate::onecw_writer::OnecwFile;
    use serde_json::json;

    fn make_synthetic_fitq_dir(
        dir: &Path,
        d: usize,
        inters: &[usize],
        srow_override: Option<u16>,
    ) -> PathBuf {
        let fitq_dir = dir.join("fitq_t3");
        fs::create_dir_all(&fitq_dir).unwrap();
        let bin_path = fitq_dir.join("layer_3.bin");
        let mut bin = Vec::new();

        // shared_w1_sign_in [d/32] u32 at offset 0
        for w in 0..(d / 32) {
            bin.extend_from_slice(&(0xA5A5_0000u32 | (w as u32)).to_le_bytes());
        }

        let d_tiles = d / 16;
        let tile_bytes = 96usize;
        let mut experts_json = Vec::new();
        for (e, &inter) in inters.iter().enumerate() {
            let i_tiles = inter / 16;

            let w1_off = bin.len() as u64;
            for r in 0..i_tiles {
                for c in 0..d_tiles {
                    for b in 0..tile_bytes {
                        bin.push(((e * 17 + r * 3 + c + b) & 0xFF) as u8);
                    }
                }
            }

            let w1_srow_off = bin.len() as u64;
            for i in 0..inter {
                let bits = srow_override.unwrap_or_else(|| f32_to_f16(0.5 + (i % 7) as f32 * 0.25));
                bin.extend_from_slice(&bits.to_le_bytes());
            }

            let w1_osign_off = bin.len() as u64;
            for w in 0..(inter / 32) {
                // Alternating sign bits: odd indices negative (0xAAAA_AAAA)
                let pat = if (e + w) % 2 == 0 {
                    0xAAAA_AAAAu32
                } else {
                    0x5555_5555u32
                };
                bin.extend_from_slice(&pat.to_le_bytes());
            }

            let w2_off = bin.len() as u64;
            for dr in 0..d_tiles {
                for ic in 0..i_tiles {
                    for b in 0..tile_bytes {
                        bin.push(((e * 31 + dr * 5 + ic * 7 + b) & 0xFF) as u8);
                    }
                }
            }

            let w2_srow_off = bin.len() as u64;
            for j in 0..d {
                let bits = f32_to_f16(1.0 + (j % 5) as f32 * 0.125);
                bin.extend_from_slice(&bits.to_le_bytes());
            }

            let w2_isign_off = bin.len() as u64;
            for w in 0..(inter / 32) {
                bin.extend_from_slice(
                    &(0x1234_0000u32 + (e as u32) * 256 + w as u32).to_le_bytes(),
                );
            }

            let w2_osign_off = bin.len() as u64;
            for w in 0..(d / 32) {
                bin.extend_from_slice(&(0xF0F0_0F0Fu32 ^ (w as u32)).to_le_bytes());
            }

            experts_json.push(json!({
                "e": e,
                "I": inter,
                "n_live": inter - 10,
                "w1_code": "t3",
                "w2_code": "t3",
                "w1_unit": 0.020899745f32,
                "w2_unit": 0.020899745f32,
                "rot_w1_out": 64,
                "rot_w2_in": 64,
                "rot_w2_out": 128,
                "w1_off": w1_off,
                "w1_srow_off": w1_srow_off,
                "w1_osign_off": w1_osign_off,
                "w2_off": w2_off,
                "w2_srow_off": w2_srow_off,
                "w2_isign_off": w2_isign_off,
                "w2_osign_off": w2_osign_off,
            }));
        }

        fs::write(&bin_path, &bin).unwrap();
        let manifest = json!({
            "format": "ml5_fitq_v1",
            "clamp_scale": 16.0,
            "rot_in": 128,
            "rot_mid": 64,
            "rot_out": 128,
            "layers": {
                "3": {
                    "file": "layer_3.bin",
                    "ck_prefix": "layers.5",
                    "n_experts": inters.len(),
                    "hidden_size": d,
                    "shared_w1_rot_in": 128,
                    "shared_w1_sign_in_off": 0,
                    "experts": experts_json,
                }
            }
        });
        let mp = fitq_dir.join("manifest.json");
        fs::write(&mp, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
        mp
    }

    #[test]
    fn pack_fitq_relu2_tp2_roundtrip_and_alignment() {
        let tmp = std::env::temp_dir().join(format!("onecat_test_ml5_fitq_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let d = 128usize;
        let inters = [128usize, 256usize];
        make_synthetic_fitq_dir(&tmp, d, &inters, None);

        let manifest = Mistral5FitqManifest::load_opt(&tmp).unwrap().unwrap();
        assert!(manifest.has_layer("layers.5"));

        let out_dir = tmp.join("out_tp2");
        fs::create_dir_all(&out_dir).unwrap();
        let mut writers: Vec<StreamingOnecwWriter> = (0..2)
            .map(|r| {
                let mut w = StreamingOnecwWriter::create(
                    out_dir.join(format!("rank{r}.1cw")),
                    r as u32,
                    2,
                    2,
                    1,
                    0,
                    Some(0),
                    Some(6),
                    "Mistral5ForCausalLM",
                    true,
                )
                .unwrap();
                w.finish_replicated_phase().unwrap();
                w
            })
            .collect();

        emit_mistral5_fitq_relu2_layer(&mut writers, &manifest, "layers.5", "layers.5", true)
            .unwrap();
        for w in writers {
            w.finish().unwrap();
        }

        for r in 0..2 {
            let f = OnecwFile::open(&out_dir.join(format!("rank{r}.1cw"))).unwrap();
            let pool = f
                .read_tensor_bytes("layers.5.experts.fitq_relu2.pool")
                .unwrap()
                .unwrap();
            let ex_raw = f
                .read_tensor_bytes("layers.5.experts.fitq_relu2.experts")
                .unwrap()
                .unwrap();
            let signs = f
                .read_tensor_bytes("layers.5.experts.fitq_relu2.w1_in_signs")
                .unwrap()
                .unwrap();
            let meta_b = f
                .read_tensor_bytes("layers.5.experts.fitq_relu2.meta")
                .unwrap()
                .unwrap();

            assert_eq!(ex_raw.len(), 2 * 64);
            assert_eq!(signs.len(), (d / 32) * 4);
            let meta: Vec<i32> = meta_b
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(meta[0], 1); // version
            assert_eq!(meta[1], 2); // num_experts
            assert_eq!(meta[2], d as i32);
            assert_eq!(meta[3], 128); // max_inter_on_rank = 256 / 2
            assert_eq!(meta[4], 2); // t3
            assert_eq!(meta[5], 2); // t3
            assert_eq!(meta[6..10], [128, 64, 64, 128]);
            assert_eq!(f32::from_bits(meta[10] as u32), 16.0);

            // Check both expert records: alignment, inter, sign bit folding, w2_isign slice.
            for e in 0..2 {
                let rec = &ex_raw[e * 64..(e + 1) * 64];
                let w1_off = i64::from_le_bytes(rec[0..8].try_into().unwrap()) as usize;
                let w2_off = i64::from_le_bytes(rec[8..16].try_into().unwrap()) as usize;
                let w1_svh_off = i64::from_le_bytes(rec[16..24].try_into().unwrap()) as usize;
                let w2_svh_off = i64::from_le_bytes(rec[24..32].try_into().unwrap()) as usize;
                let w2_isign_off = i64::from_le_bytes(rec[32..40].try_into().unwrap()) as usize;
                let inter_loc = i32::from_le_bytes(rec[40..44].try_into().unwrap()) as usize;
                let w1_unit = f32::from_le_bytes(rec[44..48].try_into().unwrap());
                let w2_unit = f32::from_le_bytes(rec[48..52].try_into().unwrap());

                for off in [w1_off, w2_off, w1_svh_off, w2_svh_off, w2_isign_off] {
                    assert_eq!(off % 256, 0, "offset {off} not 256B aligned");
                }
                assert_eq!(inter_loc, inters[e] / 2);
                assert!((w1_unit - 0.020899745).abs() < 1e-7);
                assert!((w2_unit - 0.020899745).abs() < 1e-7);

                // Verify bit-15 osign fold on w1_svh
                let i_start = r * inter_loc;
                for i in 0..inter_loc {
                    let g = i_start + i;
                    let word = u16::from_le_bytes([
                        pool[w1_svh_off + i * 2],
                        pool[w1_svh_off + i * 2 + 1],
                    ]);
                    let w_idx = g / 32;
                    let expect_neg = if (e + w_idx).is_multiple_of(2) {
                        (g & 1) == 1
                    } else {
                        (g & 1) == 0
                    };
                    assert_eq!((word & 0x8000) != 0, expect_neg);
                }

                // Verify w2_isign word slice
                let first_isign =
                    u32::from_le_bytes(pool[w2_isign_off..w2_isign_off + 4].try_into().unwrap());
                assert_eq!(
                    first_isign,
                    0x1234_0000u32 + (e as u32) * 256 + (i_start / 32) as u32
                );
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn reject_non_positive_srow() {
        let tmp =
            std::env::temp_dir().join(format!("onecat_test_ml5_fitq_bad_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Zero srow must be refused.
        make_synthetic_fitq_dir(&tmp, 128, &[128], Some(0x0000));
        let manifest = Mistral5FitqManifest::load_opt(&tmp).unwrap().unwrap();
        let err = build_rank_fitq_layer(
            &manifest,
            manifest.layer_for("layers.5").unwrap(),
            0,
            2,
            2,
            2,
            96,
            96,
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid FITQ srow"), "got: {err}");

        // Negative srow must be refused.
        make_synthetic_fitq_dir(&tmp, 128, &[128], Some(f32_to_f16(-1.0)));
        let manifest = Mistral5FitqManifest::load_opt(&tmp).unwrap().unwrap();
        let err = build_rank_fitq_layer(
            &manifest,
            manifest.layer_for("layers.5").unwrap(),
            0,
            2,
            2,
            2,
            96,
            96,
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid FITQ srow"), "got: {err}");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn uneven_tp3_slicing_stays_64_aligned() {
        // I = 192 -> 3 blocks of 64 -> 64, 64, 64
        assert_eq!(fitq_rank_inter_slice(192, 0, 3).unwrap(), (0, 64));
        assert_eq!(fitq_rank_inter_slice(192, 1, 3).unwrap(), (64, 64));
        assert_eq!(fitq_rank_inter_slice(192, 2, 3).unwrap(), (128, 64));
        // I = 256 -> 4 blocks of 64 -> 128, 64, 64
        assert_eq!(fitq_rank_inter_slice(256, 0, 3).unwrap(), (0, 128));
        assert_eq!(fitq_rank_inter_slice(256, 1, 3).unwrap(), (128, 64));
        assert_eq!(fitq_rank_inter_slice(256, 2, 3).unwrap(), (192, 64));
    }

    #[test]
    fn pack_mistral5_fitq_t3_plus_sm8_dense_tp2_end_to_end() {
        use crate::pack_mistral5::{Mistral5PackOptions, pack_mistral5_to_onecw};
        use crate::stream_writer::f32_to_bf16_rne;

        let tmp = std::env::temp_dir().join(format!(
            "onecat_test_ml5_fitq_sm8_e2e_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let src_dir = tmp.join("src");
        let out_dir = tmp.join("out");
        fs::create_dir_all(&src_dir).unwrap();

        // Dimensions: all K % 128 == 0 at TP=2, realistic non-64 n for w_decay/w_beta/weights_proj.
        let h = 256usize;
        let inter_dense = 256usize;
        let vocab = 128usize;
        let lat = 256usize; // local=128 at TP=2 (% 128 == 0)
        let shared_inter = 256usize; // local=128 at TP=2 (% 128 == 0)
        let n_heads = 4usize; // local=2, head_dim=64 -> local_q_dim=128 (% 128 == 0)
        let head_dim = 64usize;
        let kh = 4usize; // local=2
        let vh = 4usize; // local=2 -> w_decay local_n=2 (pads to 64!), w_beta local_n=6 (pads to 64!)
        let kd = 64usize;
        let vd = 64usize; // local out_dim = 2*64 = 128 (% 128 == 0)
        let r_hh = 3usize;
        let idx_h = 8usize; // weights_proj n=8 (pads to 64!)
        let idx_d = 64usize;
        let n_exp = 2usize;

        // Build safetensors file with BF16 weights + FP32 biases/logits.
        let mut header_map = serde_json::Map::new();
        let mut payload = Vec::<u8>::new();
        let mut push_t = |name: &str, shape: &[usize], is_f32: bool, val: f32| {
            let start = payload.len();
            let elems: usize = shape.iter().product();
            if is_f32 {
                let b = val.to_le_bytes();
                for _ in 0..elems {
                    payload.extend_from_slice(&b);
                }
            } else {
                let b = f32_to_bf16_rne(val).to_le_bytes();
                for _ in 0..elems {
                    payload.extend_from_slice(&b);
                }
            }
            let end = payload.len();
            header_map.insert(
                name.to_string(),
                json!({
                    "dtype": if is_f32 { "F32" } else { "BF16" },
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        };

        push_t("tok_embeddings.weight", &[vocab, h], false, 0.05);
        push_t("norm.weight", &[h], false, 1.0);
        push_t("output.weight", &[vocab, h], false, 0.04);
        push_t("wide_residual_readout.read_logit", &[3], true, 0.1);

        // Layer 0: GDP mixer; Layer 1: Dense FFN ("M-")
        push_t("layers.0.attention_norm.weight", &[h], false, 1.0);
        push_t("layers.0.attention.wq.weight", &[kh * kd, h], false, 0.02);
        push_t(
            "layers.0.attention.wk.weight",
            &[kh * r_hh * kd, h],
            false,
            0.02,
        );
        push_t(
            "layers.0.attention.wv.weight",
            &[vh * r_hh * vd, h],
            false,
            0.02,
        );
        push_t(
            "layers.0.attention.wo_gate.weight",
            &[vh * vd, h],
            false,
            0.02,
        );
        push_t("layers.0.attention.w_decay.weight", &[vh, h], false, 0.02);
        push_t(
            "layers.0.attention.w_beta.weight",
            &[vh * r_hh, h],
            false,
            0.02,
        );
        push_t("layers.0.attention.wo.weight", &[h, vh * vd], false, 0.02);
        push_t(
            "layers.0.attention.q_conv1d.weight",
            &[kh * kd, 1, 4],
            false,
            0.02,
        );
        push_t(
            "layers.0.attention.k_conv1d.weight",
            &[kh * r_hh * kd, 1, 4],
            false,
            0.02,
        );
        push_t(
            "layers.0.attention.v_conv1d.weight",
            &[vh * r_hh * vd, 1, 4],
            false,
            0.02,
        );
        push_t("layers.0.attention.o_norm.weight", &[vh * vd], false, 1.0);
        push_t("layers.0.attention.decay.A_log", &[vh], true, -1.0);
        push_t("layers.1.ffn_norm.weight", &[h], false, 1.0);
        push_t("layers.1.ffn.ffn.w1.weight", &[inter_dense, h], false, 0.02);
        push_t("layers.1.ffn.ffn.w2.weight", &[h, inter_dense], false, 0.02);

        // Layer 2: DSA + Shortcut LatentMoE ("*E", empty layer 3)
        push_t("layers.2.attention_norm.weight", &[h], false, 1.0);
        push_t(
            "layers.2.attention.wq.weight",
            &[n_heads * head_dim, h],
            false,
            0.02,
        );
        push_t("layers.2.attention.wk.weight", &[head_dim, h], false, 0.02);
        push_t("layers.2.attention.wv.weight", &[head_dim, h], false, 0.02);
        push_t(
            "layers.2.attention.wo.weight",
            &[h, n_heads * head_dim],
            false,
            0.02,
        );
        push_t(
            "layers.2.attention.indexer.wk.weight",
            &[idx_d, h],
            false,
            0.02,
        );
        push_t(
            "layers.2.attention.indexer.wq_b.weight",
            &[idx_h * idx_d, h],
            false,
            0.02,
        );
        push_t(
            "layers.2.attention.indexer.weights_proj.weight",
            &[idx_h, h],
            false,
            0.02,
        );
        push_t(
            "layers.2.attention.indexer.q_input_norm.weight",
            &[h],
            false,
            1.0,
        );
        push_t(
            "layers.2.attention.indexer.k_norm.weight",
            &[idx_d],
            false,
            1.0,
        );
        push_t("layers.2.ffn_norm.weight", &[h], false, 1.0);
        push_t("layers.2.ffn.gate.weight", &[n_exp, h], false, 0.03);
        push_t("layers.2.ffn.router_biases", &[n_exp], true, 0.0);
        push_t(
            "layers.2.ffn.routed_expert_down_proj.weight",
            &[lat, h],
            false,
            0.02,
        );
        push_t("layers.2.ffn.routed_expert_norm.weight", &[lat], false, 1.0);
        push_t(
            "layers.2.ffn.routed_expert_up_proj.weight",
            &[h, lat],
            false,
            0.02,
        );
        push_t(
            "layers.2.ffn.shared_experts.w1.weight",
            &[shared_inter, h],
            false,
            0.02,
        );
        push_t(
            "layers.2.ffn.shared_experts.w2.weight",
            &[h, shared_inter],
            false,
            0.02,
        );

        // MTP layer 0
        push_t("mtp_norm_e.weight", &[h], false, 1.0);
        push_t("mtp_norm_h.weight", &[h], false, 1.0);
        push_t("mtp_norm.weight", &[h], false, 1.0);
        push_t("mtp_linear.weight", &[h, 2 * h], false, 0.02);
        push_t("mtp_layers.0.attention_norm.weight", &[h], false, 1.0);
        push_t(
            "mtp_layers.0.attention.wq.weight",
            &[n_heads * head_dim, h],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.attention.wk.weight",
            &[head_dim, h],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.attention.wv.weight",
            &[head_dim, h],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.attention.wo.weight",
            &[h, n_heads * head_dim],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.attention.indexer.wk.weight",
            &[idx_d, h],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.attention.indexer.wq_b.weight",
            &[idx_h * idx_d, h],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.attention.indexer.weights_proj.weight",
            &[idx_h, h],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.attention.indexer.q_input_norm.weight",
            &[h],
            false,
            1.0,
        );
        push_t(
            "mtp_layers.0.attention.indexer.k_norm.weight",
            &[idx_d],
            false,
            1.0,
        );
        push_t("mtp_layers.0.ffn_norm.weight", &[h], false, 1.0);
        push_t("mtp_layers.0.ffn.gate.weight", &[n_exp, h], false, 0.03);
        push_t(
            "mtp_layers.0.ffn.routed_expert_down_proj.weight",
            &[lat, h],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.ffn.routed_expert_norm.weight",
            &[lat],
            false,
            1.0,
        );
        push_t(
            "mtp_layers.0.ffn.routed_expert_up_proj.weight",
            &[h, lat],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.ffn.shared_experts.w1.weight",
            &[shared_inter, h],
            false,
            0.02,
        );
        push_t(
            "mtp_layers.0.ffn.shared_experts.w2.weight",
            &[h, shared_inter],
            false,
            0.02,
        );

        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut st_buf = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        st_buf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_buf.extend_from_slice(&hdr_bytes);
        st_buf.extend_from_slice(&payload);
        fs::write(
            src_dir.join("consolidated-00001-of-00001.safetensors"),
            &st_buf,
        )
        .unwrap();

        let params = json!({
            "dim": h, "n_layers": 4, "head_dim": head_dim, "hidden_dim": inter_dense,
            "n_heads": n_heads, "n_kv_heads": 1, "vocab_size": vocab, "tied_embeddings": false,
            "hybrid_layer_pattern": "M-*E", "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": { "n_qk_heads": kh, "n_v_heads": vh, "qk_head_dim": kd, "v_head_dim": vd, "conv_kernel_size": 4, "num_householder": r_hh },
            "dsa": { "topk": 64, "n_heads": idx_h, "head_dim": idx_d },
            "moe": { "num_experts": n_exp, "num_experts_per_tok": 2, "expert_hidden_dim": 256, "num_shared_experts": 1, "expert_latent_dim": lat, "routed_scale": 3.16 },
            "mtp": { "n_layers": 1, "depth": 3, "is_moe": true },
            "residual": { "wide_residual": { "num_residuals": 3, "retention": { "max_forget": 0.1 } } }
        });
        fs::write(
            src_dir.join("params.json"),
            serde_json::to_string_pretty(&params).unwrap(),
        )
        .unwrap();

        // Add FITQ-t3 manifest with both trunk layers.2 and mtp_layers.0.
        make_synthetic_fitq_dir(&src_dir, lat, &[128, 256], None);
        let mp = src_dir.join("fitq_t3/manifest.json");
        let mut m: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&mp).unwrap()).unwrap();
        let mut l2 = m["layers"]["3"].clone();
        l2["ck_prefix"] = json!("layers.2");
        let mut lmtp = m["layers"]["3"].clone();
        lmtp["ck_prefix"] = json!("mtp_layers.0");
        m["layers"] = json!({ "1": l2, "mtp": lmtp });
        fs::write(&mp, serde_json::to_string_pretty(&m).unwrap()).unwrap();

        let opts = Mistral5PackOptions {
            tp_size: 2,
            shard_embed_tokens: true,
            skip_vision: true,
            checksum: true,
            ..Mistral5PackOptions::default()
        };
        let summary = pack_mistral5_to_onecw(&src_dir, &out_dir, &opts).unwrap();
        assert_eq!(summary.tp_size, 2);
        assert!(summary.has_mtp);

        let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
        let has = |k: &str| f0.manifest().tensors.iter().any(|t| t.name == k);
        let meta = |k: &str| f0.manifest().tensors.iter().find(|t| t.name == k).unwrap();

        // 1-plane SM8 tensors (no _lo)
        for p in [
            "layers.0.attention.wq",
            "layers.0.attention.wk",
            "layers.0.attention.wv",
            "layers.0.attention.wo_gate",
            "layers.0.attention.wo",
            "layers.1.ffn.ffn.w1",
            "layers.1.ffn.ffn.w2",
            "layers.2.attention.wq",
            "layers.2.attention.wk",
            "layers.2.attention.wv",
            "layers.2.attention.wo",
            "layers.2.routed_expert_down_proj",
            "layers.2.routed_expert_up_proj",
            "layers.2.shared_experts.w1",
            "layers.2.shared_experts.w2",
            "mtp.eh_proj",
            "mtp.layers.0.routed_expert_down_proj",
        ] {
            let q = meta(&format!("{p}.qweight"));
            assert_eq!(q.dtype, "w8a16", "{p}");
            assert_eq!(q.layout, "sm8_g128", "{p}");
            assert!(has(&format!("{p}.scales")), "{p}.scales");
            assert!(!has(&format!("{p}.qweight_lo")), "{p} should be 1-plane");
        }

        // 2-plane SM8 tensors
        for p in [
            "lm_head",
            "layers.0.attention.w_decay",
            "layers.0.attention.w_beta",
            "layers.2.attention.indexer.wk",
            "layers.2.attention.indexer.wq_b",
            "layers.2.attention.indexer.weights_proj",
            "layers.2.gate",
            "mtp.layers.0.gate",
        ] {
            assert!(has(&format!("{p}.qweight")), "{p}");
            assert!(has(&format!("{p}.scales")), "{p}");
            assert!(has(&format!("{p}.qweight_lo")), "{p} must be 2-plane");
            assert!(has(&format!("{p}.scales_lo")), "{p} must be 2-plane");
        }

        // Check n_pad=64 rounding for small-N sensitive tensors & replicated down_proj shape
        assert_eq!(
            meta("layers.0.attention.w_decay.qweight").shape,
            vec![64, h as i64]
        );
        assert_eq!(
            meta("layers.0.attention.w_beta.qweight").shape,
            vec![64, h as i64]
        );
        assert_eq!(
            meta("layers.2.attention.indexer.weights_proj.qweight").shape,
            vec![64, h as i64]
        );
        assert_eq!(
            meta("layers.2.routed_expert_down_proj.qweight").shape,
            vec![lat as i64, h as i64]
        );
        assert_eq!(
            meta("lm_head.qweight").shape,
            vec![(vocab / 2) as i64, h as i64]
        );

        // Unquantized FP16/FP32 tensors remain intact
        assert_eq!(meta("embed_tokens.weight").dtype, "fp16");
        assert_eq!(meta("norm.weight").dtype, "fp16");
        assert_eq!(meta("layers.0.attention.q_conv1d.weight").dtype, "fp16");

        // Both trunk and MTP FITQ-t3 pools emitted
        for pref in [
            "layers.2.experts.fitq_relu2",
            "mtp.layers.0.experts.fitq_relu2",
        ] {
            assert_eq!(meta(&format!("{pref}.pool")).layout, "fitq_trellis");
            assert!(has(&format!("{pref}.experts")));
            assert!(has(&format!("{pref}.w1_in_signs")));
            assert!(has(&format!("{pref}.meta")));
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
