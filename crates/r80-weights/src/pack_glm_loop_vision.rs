// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4's picture part for CPU RAM: one file per rank, in FP16.

//! A rank keeps these weights in pinned memory and copies them to its card block by block when a picture comes. So a
//! file has them in the order of their use, and what a block needs lies in one piece: from its queries' matrix to the
//! norm behind it. Heads and feed-forward widths are divided over the ranks.

use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::gguf_dequant::{bf16_to_f32, f32_to_f16};
use crate::pack_dsv41_layers::finalize_and_verify;
use crate::pack_qwen4_aux::{packer_threads, parallel_bytes_to_fp16_with_threads};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::StreamingOnecwWriter;

const PREFIX: &str = "model.visual";
const FP16: usize = 2;
const COLOURS: usize = 3;
/// What the tower is written for, and what `vision_config` therefore has to say.
const NORM_EPS: f64 = 1e-5;
const FRAMES: usize = 2;

/// Where a rank finds its part.
pub fn vision_tower_file(rank: usize) -> String {
    format!("vision_tower_rank{rank}.1cw")
}

/// Sizes from `vision_config`.
struct Shape {
    hidden: usize,
    heads: usize,
    depth: usize,
    inter: usize,
    patch: usize,
    merge: usize,
    out: usize,
    projection: usize,
}

impl Shape {
    fn read(config: &Value) -> Result<Self> {
        let get = |key: &str| -> Result<usize> {
            let value = config.get(key).and_then(Value::as_u64);
            Ok(value.with_context(|| format!("vision_config has no '{key}'"))? as usize)
        };
        let shape = Self {
            hidden: get("hidden_size")?,
            heads: get("num_heads")?,
            depth: get("depth")?,
            inter: get("intermediate_size")?,
            patch: get("patch_size")?,
            merge: get("spatial_merge_size")?,
            out: get("out_hidden_size")?,
            projection: get("projection_intermediate_size")?,
        };
        let limit = config.get("swiglu_limit").and_then(Value::as_f64);
        ensure!(
            get("temporal_patch_size")? == FRAMES
                && config.get("rms_norm_eps").and_then(Value::as_f64) == Some(NORM_EPS)
                && config.get("hidden_act").and_then(Value::as_str) == Some("silu")
                && config.get("attention_bias").and_then(Value::as_bool) == Some(true)
                && limit.is_none_or(|l| l <= 0.0)
                && shape.heads > 0
                && shape.hidden.is_multiple_of(shape.heads),
            "the picture part differs from the one the engine has code for: {config}"
        );
        Ok(shape)
    }
}

/// Divides `count` units of `size` rows or columns as evenly as possible.
fn shares(count: usize, size: usize, ranks: usize) -> Vec<Range<usize>> {
    let cut = |rank: usize| (rank * count).div_ceil(ranks) * size;
    (0..ranks).map(|r| cut(r)..cut(r + 1)).collect()
}

/// Rows of a matrix in FP16.
fn rows(matrix: &[u8], cols: usize, rows: &Range<usize>) -> Vec<u8> {
    matrix[rows.start * cols * FP16..rows.end * cols * FP16].to_vec()
}

fn columns(matrix: &[u8], cols: usize, part: &Range<usize>) -> Vec<u8> {
    let row = matrix.chunks_exact(cols * FP16);
    row.flat_map(|row| &row[part.start * FP16..part.end * FP16])
        .copied()
        .collect()
}

/// The matrix of the convolution over groups of `merge` x `merge` patches for rows with one patch behind the other:
/// `[out, channels, y, x]` becomes `[out, y, x, channels]`.
fn patches_first(kernel: &[u8], channels: usize, places: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(kernel.len());
    for row in kernel.chunks_exact(channels * places * FP16) {
        for place in 0..places {
            for channel in 0..channels {
                let at = (channel * places + place) * FP16;
                out.extend_from_slice(&row[at..at + FP16]);
            }
        }
    }
    out
}

/// The matrix that embeds a patch of a still picture: both of its frames are the same, so their weights add up.
/// `[out, colours, frames, y, x]` in BF16 becomes `[out, colours, y, x]` in FP16.
fn still(kernel: &[u8], pixels: usize) -> Vec<u8> {
    let value = |b: &[u8; 2]| bf16_to_f32(u16::from_le_bytes(*b));
    let values: Vec<f32> = kernel.as_chunks::<2>().0.iter().map(value).collect();
    values
        .chunks_exact(FRAMES * pixels)
        .flat_map(|plane| {
            let (first, second) = plane.split_at(pixels);
            first.iter().zip(second)
        })
        .flat_map(|(a, b)| f32_to_f16(a + b).to_le_bytes())
        .collect()
}

struct Files<'a> {
    released: &'a RawSafetensorsStore,
    writers: Vec<StreamingOnecwWriter>,
    checksum: bool,
}

impl Files<'_> {
    fn raw(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        let name = format!("{PREFIX}.{name}");
        let meta = self.released.meta(&name);
        let meta = meta.with_context(|| format!("the released model has no tensor '{name}'"))?;
        ensure!(
            meta.dtype == RawStDtype::Bf16 && meta.shape == shape,
            "'{name}' is {:?} {:?}, expected BF16 {shape:?}",
            meta.dtype,
            meta.shape
        );
        self.released.read_tensor(&name)
    }

    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        let raw = self.raw(name, shape)?;
        parallel_bytes_to_fp16_with_threads(RawStDtype::Bf16, &raw, packer_threads())
    }

    /// Writes the part of every rank: its shape and its values in FP16.
    fn put(&mut self, name: &str, part: impl Fn(usize) -> (Vec<usize>, Vec<u8>)) -> Result<()> {
        for (rank, writer) in self.writers.iter_mut().enumerate() {
            let (shape, bytes) = part(rank);
            ensure!(
                shape.iter().product::<usize>() * FP16 == bytes.len(),
                "'{name}': {shape:?} is not {} bytes",
                bytes.len()
            );
            ensure!(
                bytes.as_chunks::<2>().0.iter().all(|b| b[1] & 0x7C != 0x7C),
                "'{name}' has values beyond FP16"
            );
            let (dims, size) = (shape.iter().map(|&d| d as i64).collect(), bytes.len());
            writer.add_tensor(
                name,
                Some(&bytes),
                "fp16",
                "row_major",
                dims,
                size as u64,
                false,
                1.0,
                self.checksum,
            )?;
        }
        Ok(())
    }

    fn put_whole(&mut self, name: &str, shape: &[usize], values: Vec<u8>) -> Result<()> {
        self.put(name, |_| (shape.to_vec(), values.clone()))
    }

    fn copy(&mut self, name: &str, to: &str, shape: &[usize]) -> Result<()> {
        let values = self.read(name, shape)?;
        self.put_whole(to, shape, values)
    }

    /// The gate and the up matrix of a feed-forward block one below the other.
    fn put_gate_up(
        &mut self,
        [gate, up]: &[Vec<u8>; 2],
        to: &str,
        cols: Option<usize>,
        shares: &[Range<usize>],
    ) -> Result<()> {
        self.put(to, |rank| {
            let (share, width) = (&shares[rank], cols.unwrap_or(1));
            let mut both = rows(gate, width, share);
            both.extend(rows(up, width, share));
            let shape = [Some(2 * share.len()), cols].into_iter().flatten();
            (shape.collect(), both)
        })
    }

    fn put_block(&mut self, s: &Shape, block: usize, ranks: usize) -> Result<()> {
        let (hidden, head) = (s.hidden, s.hidden / s.heads);
        let from = |name: &str| format!("blocks.{block}.{name}");
        let heads = shares(s.heads, head, ranks);
        let weight = self.read(&from("attn.qkv.weight"), &[3 * hidden, hidden])?;
        let bias = self.read(&from("attn.qkv.bias"), &[3 * hidden])?;
        for (i, part) in ["q", "k", "v"].into_iter().enumerate() {
            let of = |rank: usize| {
                let share = &heads[rank];
                i * hidden + share.start..i * hidden + share.end
            };
            self.put(&from(&format!("{part}.weight")), |rank| {
                let share = of(rank);
                (vec![share.len(), hidden], rows(&weight, hidden, &share))
            })?;
            self.put(&from(&format!("{part}.bias")), |rank| {
                let share = of(rank);
                (vec![share.len()], rows(&bias, 1, &share))
            })?;
        }
        for part in ["q_norm", "k_norm"] {
            let name = format!("{part}.weight");
            self.copy(&from(&format!("attn.{name}")), &from(&name), &[head])?;
        }
        let weight = self.read(&from("attn.proj.weight"), &[hidden, hidden])?;
        self.put(&from("proj.weight"), |rank| {
            let share = &heads[rank];
            (vec![hidden, share.len()], columns(&weight, hidden, share))
        })?;
        self.copy(&from("attn.proj.bias"), &from("proj.bias"), &[hidden])?;
        self.copy(&from("norm2.weight"), &from("norm2.weight"), &[hidden])?;

        let widths = shares(s.inter / 8, 8, ranks);
        let halves = |part: &str, shape: &[usize]| -> Result<[Vec<u8>; 2]> {
            Ok([
                self.read(&from(&format!("mlp.gate_proj.{part}")), shape)?,
                self.read(&from(&format!("mlp.up_proj.{part}")), shape)?,
            ])
        };
        let weights = halves("weight", &[s.inter, hidden])?;
        let biases = halves("bias", &[s.inter])?;
        self.put_gate_up(&weights, &from("gate_up.weight"), Some(hidden), &widths)?;
        self.put_gate_up(&biases, &from("gate_up.bias"), None, &widths)?;
        let weight = self.read(&from("mlp.down_proj.weight"), &[hidden, s.inter])?;
        self.put(&from("down.weight"), |rank| {
            let share = &widths[rank];
            (vec![hidden, share.len()], columns(&weight, s.inter, share))
        })?;
        self.copy(&from("mlp.down_proj.bias"), &from("down.bias"), &[hidden])
    }

    /// From groups of patches to rows of the text model.
    fn put_merger(&mut self, s: &Shape, ranks: usize) -> Result<()> {
        let (places, out) = (s.merge * s.merge, s.out);
        let kernel = self.read("downsample.weight", &[out, s.hidden, s.merge, s.merge])?;
        let kernel = patches_first(&kernel, s.hidden, places);
        self.put_whole("downsample.weight", &[out, places * s.hidden], kernel)?;
        self.copy("downsample.bias", "downsample.bias", &[out])?;
        self.copy("merger.proj.weight", "merger.proj.weight", &[out, out])?;
        for part in ["weight", "bias"] {
            let from = format!("merger.post_projection_norm.{part}");
            self.copy(&from, &format!("merger.norm.{part}"), &[out])?;
        }
        let widths = shares(s.projection / 8, 8, ranks);
        let both = [
            self.read("merger.gate_proj.weight", &[s.projection, out])?,
            self.read("merger.up_proj.weight", &[s.projection, out])?,
        ];
        self.put_gate_up(&both, "merger.gate_up.weight", Some(out), &widths)?;
        let weight = self.read("merger.down_proj.weight", &[out, s.projection])?;
        self.put("merger.down.weight", |rank| {
            let share = &widths[rank];
            (
                vec![out, share.len()],
                columns(&weight, s.projection, share),
            )
        })
    }
}

/// Whether the released tensors include the picture part.
pub(crate) fn has_vision(released: &RawSafetensorsStore) -> bool {
    released.has(&format!("{PREFIX}.patch_embed.proj.weight"))
}

/// Writes a file per rank with the picture part and returns their size. `config` is the model's `config.json`.
pub(crate) fn write_vision_towers(
    config: &Value,
    released: &RawSafetensorsStore,
    out: &Path,
    ranks: usize,
    checksum: bool,
) -> Result<u64> {
    let vision = config.get("vision_config");
    let s = Shape::read(vision.context("config.json has no 'vision_config'")?)?;
    let writers = (0..ranks)
        .map(|r| {
            StreamingOnecwWriter::create(
                out.join(vision_tower_file(r)),
                r as u32,
                ranks as u32,
                ranks as u32,
                1,
                0,
                None,
                None,
                "glm_loop_vision",
                false,
            )
        })
        .collect::<Result<_>>()?;
    let mut files = Files {
        released,
        writers,
        checksum,
    };
    let pixels = s.patch * s.patch;
    let kernel = [s.hidden, COLOURS, FRAMES, s.patch, s.patch];
    let kernel = files.raw("patch_embed.proj.weight", &kernel)?;
    let shape = [s.hidden, COLOURS * pixels];
    files.put_whole("patch_embed.weight", &shape, still(&kernel, pixels))?;
    files.copy("patch_embed.proj.bias", "patch_embed.bias", &[s.hidden])?;
    for block in 0..s.depth {
        let norm = format!("blocks.{block}.norm1.weight");
        files.copy(&norm, &norm, &[s.hidden])?;
        files.put_block(&s, block, ranks)?;
    }
    files.copy("post_layernorm.weight", "post_norm.weight", &[s.hidden])?;
    files.put_merger(&s, ranks)?;
    let stats = finalize_and_verify(files.writers, false)?;
    Ok(stats.iter().map(|s| s.file_bytes).sum())
}

/// Packs the picture part alone, from a folder with the released tensors.
pub fn pack_glm_loop_vision(
    config: &Path,
    released: &Path,
    out: &Path,
    ranks: usize,
) -> Result<u64> {
    let text = std::fs::read(config).with_context(|| config.display().to_string())?;
    let released = RawSafetensorsStore::open(released)?;
    write_vision_towers(&serde_json::from_slice(&text)?, &released, out, ranks, true)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::fitq_folder::tests::{Stored, write_safetensors};
    use crate::gguf_dequant::f16_to_f32;
    use crate::onecw_writer::OnecwFile;

    const HIDDEN: usize = 32;
    const HEADS: usize = 4;
    const INTER: usize = 48;
    const PATCH: usize = 2;
    const OUT: usize = 16;
    const PROJECTION: usize = 24;

    /// The number at a place of a tensor: small whole ones, which are exact in BF16.
    fn number(name: &str, at: usize) -> f32 {
        let seed = name
            .bytes()
            .fold(3usize, |h, b| (h * 31 + b as usize) % 8191);
        ((seed + at * 37 + at / 89) % 127) as f32 - 63.0
    }

    fn stored(name: &str, shape: &[usize]) -> Stored {
        let count = shape.iter().product();
        let value = |at| ((number(name, at).to_bits() >> 16) as u16).to_le_bytes();
        let bytes = (0..count).flat_map(value).collect();
        (format!("{PREFIX}.{name}"), "BF16", shape.to_vec(), bytes)
    }

    fn released() -> Vec<Stored> {
        let mut out = vec![
            stored("patch_embed.proj.weight", &[HIDDEN, 3, 2, PATCH, PATCH]),
            stored("patch_embed.proj.bias", &[HIDDEN]),
            stored("post_layernorm.weight", &[HIDDEN]),
            stored("downsample.weight", &[OUT, HIDDEN, 2, 2]),
            stored("downsample.bias", &[OUT]),
            stored("merger.proj.weight", &[OUT, OUT]),
            stored("merger.post_projection_norm.weight", &[OUT]),
            stored("merger.post_projection_norm.bias", &[OUT]),
            stored("merger.gate_proj.weight", &[PROJECTION, OUT]),
            stored("merger.up_proj.weight", &[PROJECTION, OUT]),
            stored("merger.down_proj.weight", &[OUT, PROJECTION]),
        ];
        for b in 0..2 {
            let mut add = |name: &str, shape: &[usize]| {
                out.push(stored(&format!("blocks.{b}.{name}"), shape));
            };
            add("norm1.weight", &[HIDDEN]);
            add("norm2.weight", &[HIDDEN]);
            add("attn.qkv.weight", &[3 * HIDDEN, HIDDEN]);
            add("attn.qkv.bias", &[3 * HIDDEN]);
            add("attn.q_norm.weight", &[HIDDEN / HEADS]);
            add("attn.k_norm.weight", &[HIDDEN / HEADS]);
            add("attn.proj.weight", &[HIDDEN, HIDDEN]);
            add("attn.proj.bias", &[HIDDEN]);
            for part in ["gate", "up"] {
                add(&format!("mlp.{part}_proj.weight"), &[INTER, HIDDEN]);
                add(&format!("mlp.{part}_proj.bias"), &[INTER]);
            }
            add("mlp.down_proj.weight", &[HIDDEN, INTER]);
            add("mlp.down_proj.bias", &[HIDDEN]);
        }
        out
    }

    fn config() -> Value {
        json!({"vision_config": {
            "attention_bias": true, "depth": 2, "hidden_act": "silu", "hidden_size": HIDDEN,
            "intermediate_size": INTER, "num_heads": HEADS, "out_hidden_size": OUT, "patch_size": PATCH,
            "projection_intermediate_size": PROJECTION, "rms_norm_eps": 1e-5, "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        }})
    }

    fn values(file: &OnecwFile, name: &str) -> Vec<f32> {
        let bytes = file.read_tensor_bytes(name).unwrap().unwrap();
        let value = |b: &[u8; 2]| f16_to_f32(u16::from_le_bytes(*b));
        bytes.as_chunks::<2>().0.iter().map(value).collect()
    }

    #[test]
    fn every_rank_gets_its_share_in_the_order_of_use() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("glm_vision_{}", std::process::id()));
        let from = dir.join("released");
        std::fs::create_dir_all(&from)?;
        write_safetensors(&from.join("visual.safetensors"), &released());
        let store = RawSafetensorsStore::open(&from)?;
        assert!(has_vision(&store));
        for ranks in [1, 2, 3] {
            write_vision_towers(&config(), &store, &dir, ranks, true)?;
            let (mut heads, mut widths) = (0, 0);
            for rank in 0..ranks {
                let file = OnecwFile::open(&dir.join(vision_tower_file(rank)))?;
                let shape = |name: &str| file.tensor(name).unwrap().shape.clone();
                // Keys of block 1: its rows start behind those of the queries.
                let k = values(&file, "blocks.1.k.weight");
                let rows = shape("blocks.1.k.weight")[0] as usize;
                let first = (HIDDEN + heads) * HIDDEN;
                assert_eq!(k.len(), rows * HIDDEN);
                assert_eq!(k[7], number("blocks.1.attn.qkv.weight", first + 7));
                let bias = values(&file, "blocks.1.v.bias");
                let want = number("blocks.1.attn.qkv.bias", 2 * HIDDEN + heads + 1);
                assert_eq!(bias[1], want);
                // The output matrix is cut by columns.
                let o = values(&file, "blocks.0.proj.weight");
                let want = number("blocks.0.attn.proj.weight", 5 * HIDDEN + heads + 2);
                assert_eq!(o[5 * rows + 2], want);
                heads += rows;
                // A row of the gate, and the same of the up matrix behind all rows of the gate.
                let both = values(&file, "blocks.0.gate_up.weight");
                let width = shape("blocks.0.gate_up.weight")[0] as usize / 2;
                for (part, at) in [("gate", 0), ("up", width)] {
                    let name = format!("blocks.0.mlp.{part}_proj.weight");
                    let want = number(&name, (widths + 3) * HIDDEN + 1);
                    assert_eq!(both[(at + 3) * HIDDEN + 1], want);
                }
                let down = values(&file, "blocks.0.down.weight");
                let want = number("blocks.0.mlp.down_proj.weight", 2 * INTER + widths + 4);
                assert_eq!(down[2 * width + 4], want);
                widths += width;
                // Two frames add up, colour by colour.
                let embed = values(&file, "patch_embed.weight");
                let at = |frame: usize| (3 * 3 + 2) * 2 * PATCH * PATCH + frame * PATCH * PATCH + 1;
                let part = |frame| number("patch_embed.proj.weight", at(frame));
                assert_eq!(embed[(3 * 3 + 2) * PATCH * PATCH + 1], part(0) + part(1));
                // Channel 9 of the patch at (1, 0) of a group, in the row of output 2.
                let down = values(&file, "downsample.weight");
                let want = number("downsample.weight", 2 * HIDDEN * 4 + 9 * 4 + 2);
                assert_eq!(down[2 * HIDDEN * 4 + 2 * HIDDEN + 9], want);
                // What a block needs is one piece of the file.
                let names = file.tensor_names();
                let place = |name: &str| names.iter().position(|&n| n == name).unwrap();
                assert_eq!(
                    place("blocks.0.q.weight"),
                    place("blocks.0.norm1.weight") + 1
                );
                assert_eq!(
                    place("blocks.1.norm1.weight"),
                    place("blocks.0.down.bias") + 1
                );
                assert_eq!(place("post_norm.weight"), place("blocks.1.down.bias") + 1);
            }
            assert_eq!((heads, widths), (HIDDEN, INTER));
        }
        let mut other = config();
        other["vision_config"]["swiglu_limit"] = json!(10.0);
        assert!(write_vision_towers(&other, &store, &dir, 1, true).is_err());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
