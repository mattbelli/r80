// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Model-agnostic FITQ 1.0 streaming `.1cw` packer (`t2..t6`, mixed/asymmetric
// codes like `t2p5dt3`, per-layer safetensors `__metadata__` + trellis-shape fallback, H128
// uniform TP=3 / layer-rotated TP=4 sharding, and shared gate/up `suh` deduplication).

use std::collections::HashMap;

use anyhow::{Context, Result, bail};

use crate::pack_qwen4_aux::{packer_threads, run_ordered_pipeline, write_ranks_parallel};
use crate::st_reader::{RawSafetensorsStore, RawStMeta};
use crate::stream_writer::StreamingOnecwWriter;

/// The code of a layer whose experts have codes of their own, and where those stand in their pointers. Behind them, how
/// many blocks of 128 columns an expert is narrower than the widest one of the rank.
const PER_EXPERT_CODE: i32 = 10;
pub(crate) const CODE_SHIFT: u32 = 56;
pub(crate) const MISSING_SHIFT: u32 = 60;

const FITQ_MAGIC_MARKER: i32 = 0x4649_5451; // "FITQ"
const LEGACY_A4NX_MARKER: i32 = 0x83DC_D12Du32 as i32;

/// Descriptor for one FITQ 1.0 trellis quantization code (`t2..t6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FitqCodeMeta {
    pub(crate) id: i32,
    pub(crate) bits_x2: i32,
    pub(crate) tile_bytes: usize,
    pub(crate) default_unit: f32,
}

/// Model-agnostic specification for one FITQ 1.0 MoE expert block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FitqLayerSpec<'a> {
    /// Source safetensors prefix up to `.experts` (e.g. `"layers.0.ffn.experts"`).
    pub(crate) src_experts_prefix: &'a str,
    /// Destination `.1cw` prefix up to `.experts` (e.g. `"layers.0.ffn.experts"`).
    pub(crate) dst_experts_prefix: &'a str,
    pub(crate) num_experts: usize,
    pub(crate) layer_idx: usize,
    pub(crate) checksum: bool,
}

/// Parses a single FITQ code name (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`).
pub(crate) fn parse_fitq_code(name: &str) -> Result<FitqCodeMeta> {
    match name.trim().to_ascii_lowercase().as_str() {
        "t2" => Ok(FitqCodeMeta {
            id: 0,
            bits_x2: 4,
            tile_bytes: 64,
            default_unit: 0.018_788_15,
        }),
        "t2p5" => Ok(FitqCodeMeta {
            id: 1,
            bits_x2: 5,
            tile_bytes: 80,
            default_unit: 0.020_539_405,
        }),
        "t3" => Ok(FitqCodeMeta {
            id: 2,
            bits_x2: 6,
            tile_bytes: 96,
            default_unit: 0.020_899_745,
        }),
        "t3p5" => Ok(FitqCodeMeta {
            id: 3,
            bits_x2: 7,
            tile_bytes: 112,
            default_unit: 0.145_464_78,
        }),
        "t4" => Ok(FitqCodeMeta {
            id: 4,
            bits_x2: 8,
            tile_bytes: 128,
            default_unit: 0.120_198_84,
        }),
        "t5" => Ok(FitqCodeMeta {
            id: 5,
            bits_x2: 10,
            tile_bytes: 160,
            default_unit: 0.033_017_49,
        }),
        "t6" => Ok(FitqCodeMeta {
            id: 6,
            bits_x2: 12,
            tile_bytes: 192,
            default_unit: 0.036_778_42,
        }),
        other => bail!("unsupported FITQ code type '{other}'"),
    }
}

/// Infers `FitqCodeMeta` directly from a 3D trellis tensor's per-tile byte width
/// (`[K/16, N/16, 2*W]` u8 or `[K/16, N/16, W]` u16 -> `tile_bytes = shape[2] * elem_bytes`).
pub(crate) fn infer_fitq_code_from_tile_bytes(tile_bytes: usize) -> Result<FitqCodeMeta> {
    match tile_bytes {
        64 => parse_fitq_code("t2"),
        80 => parse_fitq_code("t2p5"),
        96 => parse_fitq_code("t3"),
        112 => parse_fitq_code("t3p5"),
        128 => parse_fitq_code("t4"),
        160 => parse_fitq_code("t5"),
        192 => parse_fitq_code("t6"),
        other => bail!(
            "cannot infer FITQ code from trellis tile_bytes={other} (expected 64/80/96/112/128/160/192)"
        ),
    }
}

/// Parses composite shorthand codes like `"t2p5dt3"` (`gate=t2p5, up=t2p5, down=t3`) or
/// uniform `"t3"` into `(gate, up, down)`.
pub(crate) fn parse_fitq_composite_code(
    spec: &str,
) -> Result<(FitqCodeMeta, FitqCodeMeta, FitqCodeMeta)> {
    let s = spec.trim().to_ascii_lowercase();
    if let Some((gu, dn)) = s.split_once('d')
        && !gu.is_empty()
        && !dn.is_empty()
    {
        let c_gu = parse_fitq_code(gu)?;
        let c_dn = parse_fitq_code(dn)?;
        return Ok((c_gu, c_gu, c_dn));
    }
    let c = parse_fitq_code(&s)?;
    Ok((c, c, c))
}

fn trellis_tile_bytes(meta: &RawStMeta, key: &str) -> Result<usize> {
    if meta.shape.len() != 3 {
        bail!("expected 3D FITQ trellis '{key}', got {:?}", meta.shape);
    }
    Ok(meta.shape[2] * meta.dtype.elem_bytes())
}

/// Resolves per-projection `(code_gate, code_up, code_down)` from safetensors `__metadata__`
/// (`fitq_code_gate`/`up`/`down`, optional composite `fitq_code`), falling back to each
/// projection's trellis tensor shape `[K/16, N/16, 2*W]` when metadata keys are omitted.
pub(crate) fn resolve_fitq_codes(
    shard_meta: Option<&HashMap<String, String>>,
    w1_tile_bytes: usize,
    w3_tile_bytes: usize,
    w2_tile_bytes: usize,
) -> Result<(FitqCodeMeta, FitqCodeMeta, FitqCodeMeta)> {
    let fallback_composite = shard_meta
        .and_then(|m| m.get("fitq_code"))
        .map(|s| parse_fitq_composite_code(s))
        .transpose()?;

    let resolve_one = |key: &str, comp: Option<FitqCodeMeta>, tb: usize| -> Result<FitqCodeMeta> {
        let code = if let Some(raw) = shard_meta.and_then(|m| m.get(key)) {
            parse_fitq_code(raw)?
        } else if let Some(c) = comp {
            c
        } else {
            infer_fitq_code_from_tile_bytes(tb)?
        };
        if code.tile_bytes != tb {
            bail!(
                "FITQ {key} tile_bytes={} disagrees with trellis tensor tile_bytes={tb}",
                code.tile_bytes
            );
        }
        Ok(code)
    };

    let c_g = resolve_one(
        "fitq_code_gate",
        fallback_composite.map(|c| c.0),
        w1_tile_bytes,
    )?;
    let c_u = resolve_one(
        "fitq_code_up",
        fallback_composite.map(|c| c.1),
        w3_tile_bytes,
    )?;
    let c_d = resolve_one(
        "fitq_code_down",
        fallback_composite.map(|c| c.2),
        w2_tile_bytes,
    )?;
    Ok((c_g, c_u, c_d))
}

/// Computes H128-aligned `(elem_start, elem_len)` shard for FITQ intermediate width.
/// - Divisible by `128 * tp` (e.g. `2304` at TP=3 -> uniform `[768, 768, 768]`).
/// - Non-divisible by `128 * tp` (e.g. `2304` at TP=4 -> layer-rotated `[640, 640, 512, 512]`
///   via `(rank + layer_idx) % tp` so every rank stays H128-aligned and VRAM-balanced).
pub(crate) fn fitq_block_shard(
    inter_full: usize,
    rank: usize,
    tp: usize,
    layer_idx: usize,
) -> Result<(usize, usize)> {
    if tp == 0 || rank >= tp || !inter_full.is_multiple_of(128) {
        bail!("fitq_block_shard: invalid inter_full={inter_full}, rank={rank}, tp={tp}");
    }
    let total_blocks = inter_full / 128;
    let base = total_blocks / tp;
    let rem = total_blocks % tp;
    let chunk_idx = if rem == 0 {
        rank
    } else {
        (rank + layer_idx) % tp
    };
    let mut start_blocks = 0usize;
    for c in 0..chunk_idx {
        start_blocks += base + usize::from(c < rem);
    }
    let my_blocks = base + usize::from(chunk_idx < rem);
    if my_blocks == 0 {
        bail!("fitq_block_shard: empty shard for inter_full={inter_full}, tp={tp}");
    }
    Ok((start_blocks * 128, my_blocks * 128))
}

/// Returns `true` when `experts_prefix` contains FITQ 1.0 trellis expert tensors.
pub(crate) fn has_fitq_experts(store: &RawSafetensorsStore, experts_prefix: &str) -> bool {
    store.has(&format!("{experts_prefix}.0.w1.trellis"))
}

fn verify_fitq_marker(store: &RawSafetensorsStore, prefix: &str) -> Result<()> {
    let key = format!("{prefix}.fitq");
    if let Some(m) = store.meta(&key) {
        if m.byte_len != 4 {
            bail!("FITQ marker '{key}' has unexpected byte_len={}", m.byte_len);
        }
        let raw = store.read_tensor(&key)?;
        let val = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if val == LEGACY_A4NX_MARKER {
            bail!("rejected legacy A4NX marker (0x83DCD12D) in '{key}'; FITQ 1.0 required");
        }
        if val != FITQ_MAGIC_MARKER {
            bail!("invalid FITQ marker 0x{val:08X} in '{key}' (expected 0x46495451)");
        }
        return Ok(());
    }
    if store.has(&format!("{prefix}.a4nx")) {
        bail!("rejected legacy .a4nx marker in '{prefix}'; FITQ 1.0 required");
    }
    bail!("missing FITQ marker '{key}'");
}

fn parse_meta_f32(meta: Option<&HashMap<String, String>>, key: &str, default: f32) -> Result<f32> {
    match meta.and_then(|m| m.get(key)) {
        Some(s) => s
            .trim()
            .parse::<f32>()
            .with_context(|| format!("invalid FITQ float metadata '{key}={s}'")),
        None => Ok(default),
    }
}

fn parse_meta_rot(
    meta: Option<&HashMap<String, String>>,
    key: &str,
    default: i32,
    allow_wide: bool,
) -> Result<i32> {
    let val = match meta.and_then(|m| m.get(key)) {
        Some(s) => s
            .trim()
            .parse::<i32>()
            .with_context(|| format!("invalid FITQ int metadata '{key}={s}'"))?,
        None => default,
    };
    let valid = if allow_wide {
        matches!(val, 128 | 256 | 512 | 1024)
    } else {
        val == 128
    };
    if !valid {
        bail!("unsupported FITQ rotation size {key}={val}");
    }
    Ok(val)
}

/// The three matrices of an expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpertRole {
    Gate,
    Up,
    Down,
}

impl ExpertRole {
    const ALL: [Self; 3] = [Self::Gate, Self::Up, Self::Down];

    const fn runtime_name(self) -> &'static str {
        match self {
            Self::Gate => "w1",
            Self::Up => "w3",
            Self::Down => "w2",
        }
    }
}

/// One expert matrix in the order the kernels read it: input tile first, output tile second.
pub(crate) struct ExpertMatrix {
    /// The tiles of each rank.
    pub(crate) trellis: Vec<Vec<u8>>,
    /// Input signs, +-1 in FP16.
    pub(crate) suh: Vec<u8>,
    /// Output scales times output signs in FP16.
    pub(crate) svh: Vec<u8>,
}

/// What the experts of one layer have in common. `codes` and `units` are gate, up, down.
pub(crate) struct FitqExpertLayout<'a> {
    pub(crate) dst_experts_prefix: &'a str,
    pub(crate) num_experts: usize,
    pub(crate) hidden: usize,
    /// First column and width of each rank's part of the intermediate size: one entry for all experts, or one for each.
    pub(crate) shards: &'a [Vec<(usize, usize)>],
    /// One entry for all experts, or one for each.
    pub(crate) codes: &'a [[FitqCodeMeta; 3]],
    pub(crate) units: [f32; 3],
    pub(crate) rot_in_gu: i32,
    pub(crate) rot_in_down: i32,
    pub(crate) rot_out: i32,
    pub(crate) checksum: bool,
}

impl FitqExpertLayout<'_> {
    fn shards_of(&self, expert: usize) -> &[(usize, usize)] {
        &self.shards[expert.min(self.shards.len() - 1)]
    }

    /// The widest part that a rank has of any expert.
    fn width(&self, rank: usize) -> usize {
        let widths = self.shards.iter().map(|parts| parts[rank].1);
        widths.max().unwrap_or(0)
    }

    /// Where the tiles of every gate, up and down of a rank start in their tensors, with the code and the missing blocks
    /// in the top byte: added to the address of a tensor this is the pointer that the kernels take.
    fn trellis_starts(&self, rank: usize) -> Result<Vec<u8>> {
        let mut next = [0i64; 3];
        let mut out = Vec::with_capacity(self.codes.len() * 24);
        for (e, codes) in self.codes.iter().enumerate() {
            let width = self.shards_of(e)[rank].1;
            let missing = (self.width(rank) - width) / 128;
            if missing > 7 {
                bail!("expert {e} is {missing} blocks narrower than the widest one");
            }
            let tag = (missing as i64) << MISSING_SHIFT;
            for (next, code) in next.iter_mut().zip(codes) {
                out.extend((*next | i64::from(code.id) << CODE_SHIFT | tag).to_le_bytes());
                *next += (self.hidden / 16 * width / 16 * code.tile_bytes) as i64;
            }
        }
        Ok(out)
    }
}

/// Writes the experts of one layer in the runtime layout; `read` supplies them one matrix at a time.
pub(crate) fn emit_fitq_experts<F>(
    writers: &mut [StreamingOnecwWriter],
    layout: &FitqExpertLayout<'_>,
    read: F,
) -> Result<()>
where
    F: Fn(usize, ExpertRole) -> Result<ExpertMatrix> + Sync,
{
    let FitqExpertLayout {
        dst_experts_prefix: dst,
        num_experts,
        hidden,
        shards,
        codes,
        units: [unit_g, unit_u, unit_d],
        ..
    } = *layout;
    if shards.is_empty() || shards.iter().any(|parts| parts.len() != writers.len()) {
        bail!("not a part of every expert for {} ranks", writers.len());
    }
    let Some(first_codes) = codes.first() else {
        bail!("no codes for the experts of '{dst}'");
    };
    let per_expert = codes.len() > 1;
    if per_expert && codes.len() != num_experts {
        bail!("{} codes for {num_experts} experts", codes.len());
    }
    if shards.len() > 1 && (!per_expert || shards.len() != num_experts) {
        bail!("{} divisions for {num_experts} experts", shards.len());
    }
    let k_tiles = hidden / 16;
    let mut suh = [const { Vec::new() }; 3];
    let mut svh = [const { Vec::new() }; 3];
    for (i, role) in ExpertRole::ALL.into_iter().enumerate() {
        let tile_bytes = first_codes[i].tile_bytes;
        for (r, w) in writers.iter_mut().enumerate() {
            let (shape, bytes) = if per_expert {
                let tiles = |e: usize| k_tiles * layout.shards_of(e)[r].1 / 16;
                let sizes = codes.iter().enumerate();
                let bytes = sizes.map(|(e, c)| tiles(e) * c[i].tile_bytes).sum();
                (vec![bytes], bytes)
            } else {
                let width = shards[0][r].1;
                let (first, second) = match role {
                    ExpertRole::Down => (width / 16, k_tiles),
                    _ => (k_tiles, width / 16),
                };
                let shape = vec![num_experts, first, second, tile_bytes];
                (shape, num_experts * first * second * tile_bytes)
            };
            w.begin_streamed_tensor(
                format!("{dst}.fitq_{}.trellis", role.runtime_name()),
                "uint8",
                "fitq_trellis",
                shape.into_iter().map(|d| d as i64).collect(),
                bytes as u64,
                false,
                1.0,
            )?;
        }
        run_ordered_pipeline(
            num_experts,
            2 * packer_threads(),
            packer_threads(),
            |e| read(e, role),
            |_, matrix: ExpertMatrix| {
                suh[i].push(matrix.suh);
                svh[i].push(matrix.svh);
                write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&matrix.trellis[r]))
            },
        )?;
        write_ranks_parallel(writers, |_r, w| w.end_streamed_tensor(0))?;
    }

    let [suh_g, suh_u, suh_d] = suh;
    let [svh_g, svh_u, svh_d] = svh;
    let shared_gu_suh = suh_g.iter().chain(&suh_u).all(|s| Some(s) == suh_g.first());
    if per_expert && !shared_gu_suh {
        bail!("{dst}: experts with codes of their own must share the input signs of gate and up");
    }
    // The rows of narrower experts end with zeros.
    let cut = |rows: &[Vec<u8>], r: usize| -> Vec<u8> {
        let row_bytes = layout.width(r) * 2;
        let mut out = vec![0; rows.len() * row_bytes];
        for (e, (to, row)) in out.chunks_exact_mut(row_bytes).zip(rows).enumerate() {
            let (start, width) = layout.shards_of(e)[r];
            to[..width * 2].copy_from_slice(&row[start * 2..(start + width) * 2]);
        }
        out
    };
    for (r, w) in writers.iter_mut().enumerate() {
        let width = layout.width(r);
        let mut add = |name: &str, dtype: &str, shape: Vec<i64>, bytes: Vec<u8>| {
            w.add_tensor(
                format!("{dst}.{name}"),
                Some(&bytes),
                dtype,
                "row_major",
                shape,
                bytes.len() as u64,
                false,
                1.0,
                layout.checksum,
            )
        };
        let rows = |cols: usize| vec![num_experts as i64, cols as i64];
        if shared_gu_suh {
            add(
                "fitq_w1.suh",
                "fp16",
                vec![1, hidden as i64],
                suh_g.first().cloned().unwrap_or_default(),
            )?;
        } else {
            add("fitq_w1.suh", "fp16", rows(hidden), suh_g.concat())?;
            add("fitq_w3.suh", "fp16", rows(hidden), suh_u.concat())?;
        }
        add("fitq_w1.svh", "fp16", rows(width), cut(&svh_g, r))?;
        add("fitq_w3.svh", "fp16", rows(width), cut(&svh_u, r))?;
        add("fitq_w2.suh", "fp16", rows(width), cut(&suh_d, r))?;
        add("fitq_w2.svh", "fp16", rows(hidden), svh_d.concat())?;
        if per_expert {
            let bytes = layout.trellis_starts(r)?;
            add("fitq_starts", "int64", vec![num_experts as i64, 3], bytes)?;
        }
        let [code_g, code_u, code_d] = first_codes.map(|c| match per_expert {
            true => (PER_EXPERT_CODE, 0),
            false => (c.id, c.bits_x2),
        });
        let meta: [i32; 15] = [
            width as i32,
            code_g.0,
            code_u.0,
            code_d.0,
            layout.rot_in_gu,
            layout.rot_in_down,
            layout.rot_out,
            i32::from(shared_gu_suh),
            code_g.1,
            code_u.1,
            code_d.1,
            unit_g.to_bits() as i32,
            unit_u.to_bits() as i32,
            unit_d.to_bits() as i32,
            i32::from(same_signs(&svh_d)),
        ];
        let bytes = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
        add("fitq_meta", "int32", vec![15], bytes)?;
    }
    Ok(())
}

/// Whether all rows of FP16 numbers have the same signs. The kernels then add the results of a token's experts before
/// they rotate them back.
fn same_signs(rows: &[Vec<u8>]) -> bool {
    let signs = |row: &[u8]| row.chunks_exact(2).map(|x| x[1] >> 7).collect::<Vec<_>>();
    let first = rows.first().map(|row| signs(row));
    rows.iter().all(|row| Some(signs(row)) == first)
}

/// Cuts each rank's part out of a matrix of `[outputs, inputs]` whose tiles stand in input-major order. The ranks
/// divide the outputs of gate and up, counted from `skip`, and the inputs of down.
pub(crate) fn rank_tiles(
    raw: &[u8],
    [outputs, inputs]: [usize; 2],
    skip: usize,
    tile_bytes: usize,
    role: ExpertRole,
    shards: &[(usize, usize)],
) -> Result<Vec<Vec<u8>>> {
    let row = outputs / 16 * tile_bytes;
    if raw.len() != inputs / 16 * row {
        bail!(
            "{} bytes of tiles, expected {}",
            raw.len(),
            inputs / 16 * row
        );
    }
    let cut = |&(start, width): &(usize, usize)| {
        if role == ExpertRole::Down {
            return raw[start / 16 * row..(start + width) / 16 * row].to_vec();
        }
        let first = (skip + start) / 16 * tile_bytes;
        raw.chunks_exact(row)
            .flat_map(|r| &r[first..first + width / 16 * tile_bytes])
            .copied()
            .collect()
    };
    Ok(shards.iter().map(cut).collect())
}

/// Streams a generic FITQ 1.0 routed-expert layer into per-rank `.1cw` files.
pub(crate) fn emit_fitq_experts_generic(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    spec: &FitqLayerSpec<'_>,
) -> Result<()> {
    let tp = writers.len();
    let src = spec.src_experts_prefix;
    let dst = spec.dst_experts_prefix;
    let num_experts = spec.num_experts;

    let sample_w1 = format!("{src}.0.w1.trellis");
    let sample_w3 = format!("{src}.0.w3.trellis");
    let sample_w2 = format!("{src}.0.w2.trellis");
    let w1m = store
        .meta(&sample_w1)
        .ok_or_else(|| anyhow::anyhow!("missing '{sample_w1}'"))?;
    let w3m = store
        .meta(&sample_w3)
        .ok_or_else(|| anyhow::anyhow!("missing '{sample_w3}'"))?;
    let w2m = store
        .meta(&sample_w2)
        .ok_or_else(|| anyhow::anyhow!("missing '{sample_w2}'"))?;

    let w1_tb = trellis_tile_bytes(w1m, &sample_w1)?;
    let w3_tb = trellis_tile_bytes(w3m, &sample_w3)?;
    let w2_tb = trellis_tile_bytes(w2m, &sample_w2)?;
    let k_tiles = w1m.shape[0];
    let n_tiles_full = w1m.shape[1];
    let hidden = k_tiles * 16;
    let inter_full = n_tiles_full * 16;

    let shard_meta = store.shard_metadata(&sample_w1);
    if let Some(fmt) = shard_meta.and_then(|m| m.get("fitq_format"))
        && fmt.trim() != "1.0"
    {
        bail!("unsupported fitq_format '{fmt}' in '{sample_w1}' (expected 1.0)");
    }
    let (code_g, code_u, code_d) = resolve_fitq_codes(shard_meta, w1_tb, w3_tb, w2_tb)?;
    let unit_g = parse_meta_f32(shard_meta, "fitq_unit_gate", code_g.default_unit)?;
    let unit_u = parse_meta_f32(shard_meta, "fitq_unit_up", code_u.default_unit)?;
    let unit_d = parse_meta_f32(shard_meta, "fitq_unit_down", code_d.default_unit)?;
    // Default rot_in_gu to 128 when absent (supports 128 / 256 / 512 / 1024).
    let rot_in_gu = parse_meta_rot(shard_meta, "fitq_rot_in_gu", 128, true)?;
    let rot_in_down = parse_meta_rot(shard_meta, "fitq_rot_in_down", 128, false)?;
    let rot_out = parse_meta_rot(shard_meta, "fitq_rot_out", 128, false)?;

    let shards: Vec<(usize, usize)> = (0..tp)
        .map(|r| fitq_block_shard(inter_full, r, tp, spec.layer_idx))
        .collect::<Result<Vec<_>>>()?;

    let layout = FitqExpertLayout {
        dst_experts_prefix: dst,
        num_experts,
        hidden,
        shards: std::slice::from_ref(&shards),
        codes: &[[code_g, code_u, code_d]],
        units: [unit_g, unit_u, unit_d],
        rot_in_gu,
        rot_in_down,
        rot_out,
        checksum: spec.checksum,
    };
    emit_fitq_experts(writers, &layout, |e, role| {
        let name = format!("{src}.{e}.{}", role.runtime_name());
        verify_fitq_marker(store, &name)?;
        let raw = store.read_tensor(&format!("{name}.trellis"))?;
        let (shape, code) = match role {
            ExpertRole::Gate => ([inter_full, hidden], code_g),
            ExpertRole::Up => ([inter_full, hidden], code_u),
            ExpertRole::Down => ([hidden, inter_full], code_d),
        };
        let trellis = rank_tiles(&raw, shape, 0, code.tile_bytes, role, &shards)?;
        Ok(ExpertMatrix {
            trellis,
            suh: store.read_tensor(&format!("{name}.suh"))?,
            svh: store.read_tensor(&format!("{name}.svh"))?,
        })
    })?;
    store.release_shard(&sample_w1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitq_codes_asymmetric_t2p5dt3_and_shape_fallback() {
        // Explicit asymmetric t2p5dt3 via per-role metadata keys.
        let mut meta = HashMap::new();
        meta.insert("fitq_code_gate".into(), "t2p5".into());
        meta.insert("fitq_code_up".into(), "t2p5".into());
        meta.insert("fitq_code_down".into(), "t3".into());
        let (cg, cu, cd) = resolve_fitq_codes(Some(&meta), 80, 80, 96).unwrap();
        assert_eq!((cg.id, cu.id, cd.id), (1, 1, 2));
        assert_eq!((cg.bits_x2, cu.bits_x2, cd.bits_x2), (5, 5, 6));

        // Composite shorthand fitq_code="t2p5dt3".
        let mut comp = HashMap::new();
        comp.insert("fitq_code".into(), "t2p5dt3".into());
        let (cg2, cu2, cd2) = resolve_fitq_codes(Some(&comp), 80, 80, 96).unwrap();
        assert_eq!((cg2.id, cu2.id, cd2.id), (1, 1, 2));

        // Missing metadata keys fall back cleanly to trellis tensor tile_bytes (u8 [K/16,N/16,2*W]).
        let (fg, fu, fd) = resolve_fitq_codes(None, 80, 96, 128).unwrap();
        assert_eq!((fg.id, fu.id, fd.id), (1, 2, 4)); // t2p5, t3, t4

        // Default rot_in_gu is 128 when omitted; supports 128/256/512/1024.
        assert_eq!(
            parse_meta_rot(None, "fitq_rot_in_gu", 128, true).unwrap(),
            128
        );
        for r in [128, 256, 512, 1024] {
            let mut m = HashMap::new();
            m.insert("fitq_rot_in_gu".into(), r.to_string());
            assert_eq!(
                parse_meta_rot(Some(&m), "fitq_rot_in_gu", 128, true).unwrap(),
                r
            );
        }
        let mut bad = HashMap::new();
        bad.insert("fitq_rot_in_gu".into(), "384".into());
        assert!(parse_meta_rot(Some(&bad), "fitq_rot_in_gu", 128, true).is_err());
    }

    #[test]
    fn signs_are_compared_without_the_sizes() {
        // 1.0, -2.0, 0.0 | 0.5, -1.0, 0.0 | 0.5, -1.0, -0.0 as FP16.
        let row = |v: [u16; 3]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (a, b) = (row([0x3C00, 0xC000, 0]), row([0x3800, 0xBC00, 0]));
        assert!(same_signs(&[a.clone(), b.clone()]));
        assert!(!same_signs(&[a, b, row([0x3800, 0xBC00, 0x8000])]));
    }

    #[test]
    fn fitq_block_shard_tp3_uniform_and_tp4_rotated() {
        for layer in 0..4 {
            assert_eq!(fitq_block_shard(2304, 0, 3, layer).unwrap(), (0, 768));
            assert_eq!(fitq_block_shard(2304, 1, 3, layer).unwrap(), (768, 768));
            assert_eq!(fitq_block_shard(2304, 2, 3, layer).unwrap(), (1536, 768));
        }
        let s0: Vec<(usize, usize)> = (0..4)
            .map(|r| fitq_block_shard(2304, r, 4, 0).unwrap())
            .collect();
        assert_eq!(s0, vec![(0, 640), (640, 640), (1280, 512), (1792, 512)]);
        let s1: Vec<(usize, usize)> = (0..4)
            .map(|r| fitq_block_shard(2304, r, 4, 1).unwrap())
            .collect();
        assert_eq!(s1, vec![(640, 640), (1280, 512), (1792, 512), (0, 640)]);
    }
}
