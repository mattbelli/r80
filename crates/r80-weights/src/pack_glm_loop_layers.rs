// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — What is stored as released in a GLM-5.4 layer (all but the routed experts) to the runtime layout.

use anyhow::{Context, Result, ensure};
use tracing::{info, warn};

use crate::pack_dsv41_layers::{PreparedRepEntry, emit_rep_bytes};
use crate::pack_fp8_tiles::{Fp8Matrix, SCALE_COLS, paired, tiles};
use crate::pack_glm_loop::GlmShape;
use crate::pack_qwen4_aux::write_ranks_parallel;
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw};

/// How a stage divides the work of a layer. Every entry is (first, count) per rank.
pub(crate) struct LayerSplit {
    pub(crate) heads: Vec<(usize, usize)>,
    /// The shared expert.
    pub(crate) shared: Vec<(usize, usize)>,
    /// The routed ones: one entry for all, or one for each.
    pub(crate) routed: Vec<Vec<(usize, usize)>>,
    pub(crate) dense: Vec<(usize, usize)>,
}

/// One rank's piece of a tensor.
struct Piece {
    shape: [usize; 2],
    bytes: Vec<u8>,
}

struct ShardedTensor {
    name: String,
    dtype: &'static str,
    layout: &'static str,
    pieces: Vec<Piece>,
}

pub(crate) struct GlmLayer<'a> {
    pub(crate) released: &'a RawSafetensorsStore,
    pub(crate) layer: usize,
    pub(crate) shape: &'a GlmShape,
    /// Keeps the large matrices in FP8.
    pub(crate) dense_loss: f64,
}

impl GlmLayer<'_> {
    fn name(&self, tensor: &str) -> String {
        format!("model.language_model.layers.{}.{tensor}", self.layer)
    }

    /// The bytes of a tensor, after checking its type and shape.
    fn read(&self, tensor: &str, dtype: RawStDtype, shape: &[usize]) -> Result<Vec<u8>> {
        let name = self.name(tensor);
        let meta = self.released.meta(&name);
        let meta = meta.with_context(|| format!("the released model has no tensor '{name}'"))?;
        ensure!(
            meta.dtype == dtype && meta.shape == shape,
            "'{name}' is {:?} {:?}, expected {dtype:?} {shape:?}",
            meta.dtype,
            meta.shape
        );
        self.released.read_tensor(&name)
    }

    fn fp16(&self, tensor: &str, to: &str, shape: &[usize]) -> Result<PreparedRepEntry> {
        let raw = self.read(tensor, RawStDtype::Bf16, shape)?;
        let bytes = bytes_to_fp16_raw(RawStDtype::Bf16, &raw)?;
        ensure!(
            bytes.as_chunks::<2>().0.iter().all(|b| b[1] & 0x7C != 0x7C),
            "'{}' has values beyond FP16",
            self.name(tensor)
        );
        Ok(self.entry(to, "fp16", "row_major", shape, bytes))
    }

    fn fp32(
        &self,
        tensor: &str,
        to: &str,
        dtype: RawStDtype,
        shape: &[usize],
    ) -> Result<PreparedRepEntry> {
        let bytes = bytes_to_f32_raw(dtype, &self.read(tensor, dtype, shape)?)?;
        Ok(self.entry(to, "fp32", "row_major", shape, bytes))
    }

    fn entry(
        &self,
        to: &str,
        dtype: &'static str,
        layout: &'static str,
        shape: &[usize],
        bytes: Vec<u8>,
    ) -> PreparedRepEntry {
        PreparedRepEntry {
            name: format!("layers.{}.{to}", self.layer),
            bytes,
            dtype,
            layout,
            shape: shape.iter().map(|&d| d as i64).collect(),
        }
    }

    fn fp8(&self, tensor: &str, rows: usize, cols: usize) -> Result<Fp8Matrix> {
        let codes = format!("{tensor}.weight");
        // The release names the bytes F8_E4M3, files that went through other tools U8.
        let dtype = match self.released.meta(&self.name(&codes)) {
            Some(meta) if meta.dtype == RawStDtype::U8 => RawStDtype::U8,
            _ => RawStDtype::Fp8E4m3,
        };
        let codes = self.read(&codes, dtype, &[rows, cols])?;
        let shape = [rows, cols / SCALE_COLS];
        let scales = format!("{tensor}.weight_scale_inv");
        let scales = self.read(&scales, RawStDtype::U8, &shape)?;
        Fp8Matrix::new(codes, scales, [rows, cols])
    }

    /// One of the matrices that make up nearly all bytes of a layer beside the experts: in six bits unless that costs it
    /// too much.
    fn dense(&self, tensor: &str, rows: usize, cols: usize) -> Result<Fp8Matrix> {
        let m = self.fp8(tensor, rows, cols)?;
        if self.dense_loss <= 0.0 {
            return Ok(m);
        }
        let name = self.name(tensor);
        let (six, lost) = m.in_six_bits().with_context(|| name.clone())?;
        if lost > self.dense_loss {
            warn!(name, "stays in 8 bits: 6 would lose {lost:.1e} of it");
            return Ok(m);
        }
        info!(name, "in 6 bits, loses {lost:.1e}");
        Ok(six)
    }

    /// A whole matrix in tiles.
    fn tiled(&self, tensor: &str, to: &str, m: &Fp8Matrix) -> Result<PreparedRepEntry> {
        let [rows, cols] = m.shape();
        let bytes = tiles(rows, 0..cols, |i| (m, i)).with_context(|| self.name(tensor))?;
        let (dtype, layout) = m.names();
        Ok(self.entry(&format!("{to}.weight"), dtype, layout, &[rows, cols], bytes))
    }

    /// A BF16 matrix as the sum of two FP8 ones, in tiles.
    fn tiled_planes(
        &self,
        tensor: &str,
        to: &str,
        [rows, cols]: [usize; 2],
    ) -> Result<PreparedRepEntry> {
        let raw = self.read(tensor, RawStDtype::Bf16, &[rows, cols])?;
        let values: Vec<f32> = bytes_to_f32_raw(RawStDtype::Bf16, &raw)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let [high, low] = Fp8Matrix::planes(&values, cols).with_context(|| self.name(tensor))?;
        let rows = 2 * rows;
        let bytes = tiles(rows, 0..cols, |i| paired([&high, &low], 0, i))?;
        let (dtype, layout) = high.names();
        Ok(self.entry(to, dtype, layout, &[rows, cols], bytes))
    }

    /// Divides a tensor of some type and layout: `piece(first, count)` makes the part of a rank from its share of
    /// `cuts`.
    fn divided(
        &self,
        to: &str,
        (dtype, layout): (&'static str, &'static str),
        cuts: impl Iterator<Item = (usize, usize)>,
        piece: impl Fn(usize, usize) -> Result<([usize; 2], Vec<u8>)>,
    ) -> Result<ShardedTensor> {
        let name = format!("layers.{}.{to}.weight", self.layer);
        let pieces = cuts
            .map(|(first, count)| {
                let (shape, bytes) = piece(first, count).with_context(|| name.clone())?;
                Ok(Piece { shape, bytes })
            })
            .collect::<Result<_>>()?;
        Ok(ShardedTensor {
            name,
            dtype,
            layout,
            pieces,
        })
    }

    /// Bytes of the shared expert or the dense block per column of expert width.
    pub(crate) fn bytes_per_width(&self) -> usize {
        let s = self.shape;
        let ratio = if self.is_dense() {
            s.inter / s.moe_inter
        } else {
            1
        };
        let bits = if self.dense_loss > 0.0 { 6 } else { 8 };
        3 * s.hidden * ratio * bits / 8
    }

    /// Everything that every rank holds in full.
    pub(crate) fn replicated_entries(&self) -> Result<Vec<PreparedRepEntry>> {
        let s = self.shape;
        let kv_a = s.kv_lora + s.qk_rope;
        let mut out = vec![
            self.fp16("input_layernorm.weight", "attn_norm.weight", &[s.hidden])?,
            self.fp16(
                "post_attention_layernorm.weight",
                "ffn_norm.weight",
                &[s.hidden],
            )?,
            self.fp16(
                "self_attn.q_a_layernorm.weight",
                "attn.q_norm.weight",
                &[s.q_lora],
            )?,
            self.fp16(
                "self_attn.kv_a_layernorm.weight",
                "attn.kv_norm.weight",
                &[s.kv_lora],
            )?,
        ];
        let (hidden, q_lora) = (s.hidden, s.q_lora);
        for (from, to, rows) in [
            ("self_attn.q_a_proj", "attn.wq_a", q_lora),
            ("self_attn.kv_a_proj_with_mqa", "attn.wkv", kv_a),
        ] {
            out.push(self.tiled(from, to, &self.dense(from, rows, hidden)?)?);
        }
        let search = self.name("self_attn.indexer.weights_proj.weight");
        if self.released.has(&search) {
            let (heads, dim) = (s.index_heads, s.index_dim);
            // Small, and what they decide is not a matter of degree: they stay as released.
            for (from, to, rows, cols) in [
                ("self_attn.indexer.wk", "attn.indexer.wk", dim, hidden),
                (
                    "self_attn.indexer.wq_b",
                    "attn.indexer.wq_b",
                    heads * dim,
                    q_lora,
                ),
            ] {
                out.push(self.tiled(from, to, &self.fp8(from, rows, cols)?)?);
            }
            for part in ["weight", "bias"] {
                out.push(self.fp32(
                    &format!("self_attn.indexer.k_norm.{part}"),
                    &format!("attn.indexer.k_norm.{part}"),
                    RawStDtype::Bf16,
                    &[dim],
                )?);
            }
            out.push(self.tiled_planes(
                "self_attn.indexer.weights_proj.weight",
                "attn.indexer.weights_proj.weight",
                [heads, hidden],
            )?);
        }
        if !self.is_dense() {
            let router = [s.experts, hidden];
            out.push(self.tiled_planes("mlp.gate.weight", "ffn.gate.weight", router)?);
            // Close to 36 with differences in the third decimal: anything below FP32 changes the routing.
            out.push(self.fp32(
                "mlp.gate.e_score_correction_bias",
                "ffn.gate.bias",
                RawStDtype::F32,
                &[s.experts],
            )?);
        }
        Ok(out)
    }

    pub(crate) fn is_dense(&self) -> bool {
        self.layer < self.shape.dense_layers
    }

    /// Attention and FFN matrices that are divided over the ranks, without the routed experts.
    fn sharded_tensors(&self, split: &LayerSplit) -> Result<Vec<ShardedTensor>> {
        let s = self.shape;
        let heads = |size: usize| split.heads.iter().map(move |&(a, n)| (a * size, n * size));
        let (qk, kv, hidden) = (s.qk_nope + s.qk_rope, s.qk_nope + s.v_head, s.hidden);
        let rows = |m: &Fp8Matrix, cols: usize, first: usize, count: usize| {
            Ok(([count, cols], tiles(count, 0..cols, |i| (m, first + i))?))
        };
        let columns = |m: &Fp8Matrix, first: usize, count: usize| {
            let bytes = tiles(hidden, first..first + count, |i| (m, i))?;
            Ok(([hidden, count], bytes))
        };
        let q_b = self.dense("self_attn.q_b_proj", s.heads * qk, s.q_lora)?;
        let kv_b = self.fp8("self_attn.kv_b_proj", s.heads * kv, s.kv_lora)?;
        let o = self.dense("self_attn.o_proj", hidden, s.heads * s.v_head)?;
        let mut out = vec![
            self.divided("attn.wq_b", q_b.names(), heads(qk), |a, n| {
                rows(&q_b, s.q_lora, a, n)
            })?,
            // As released: the loader turns it before it rounds it again.
            self.divided("attn.wkv_b", kv_b.names(), heads(kv), |a, n| {
                rows(&kv_b, s.kv_lora, a, n)
            })?,
            self.divided("attn.wo", o.names(), heads(s.v_head), |a, n| {
                columns(&o, a, n)
            })?,
        ];
        let (from, to, inter, cuts) = if self.is_dense() {
            ("mlp", "ffn", s.inter, &split.dense)
        } else {
            let (from, to) = ("mlp.shared_experts", "ffn.shared_experts");
            (from, to, s.moe_inter, &split.shared)
        };
        let gate = self.dense(&format!("{from}.gate_proj"), inter, hidden)?;
        let up = self.dense(&format!("{from}.up_proj"), inter, hidden)?;
        let down = self.dense(&format!("{from}.down_proj"), hidden, inter)?;
        let gate_up = |first: usize, count: usize| {
            let bytes = tiles(2 * count, 0..hidden, |i| paired([&gate, &up], first, i))?;
            Ok(([2 * count, hidden], bytes))
        };
        let cuts = || cuts.iter().copied();
        let to_gate_up = format!("{to}.gate_up_proj");
        out.push(self.divided(&to_gate_up, gate.names(), cuts(), gate_up)?);
        let to_down = format!("{to}.down_proj");
        out.push(self.divided(&to_down, down.names(), cuts(), |a, n| columns(&down, a, n))?);
        Ok(out)
    }

    /// Writes the divided tensors of this layer, without the routed experts.
    pub(crate) fn emit_sharded(
        &self,
        writers: &mut [StreamingOnecwWriter],
        split: &LayerSplit,
        checksum: bool,
    ) -> Result<()> {
        let tensors = self.sharded_tensors(split)?;
        write_ranks_parallel(writers, |r, w| {
            for t in &tensors {
                let Piece { shape, bytes } = &t.pieces[r];
                w.add_tensor(
                    &t.name,
                    Some(bytes),
                    t.dtype,
                    t.layout,
                    shape.map(|d| d as i64).to_vec(),
                    bytes.len() as u64,
                    false,
                    1.0,
                    checksum,
                )?;
            }
            Ok(())
        })
    }
}

pub(crate) fn emit_replicated(
    writers: &mut [StreamingOnecwWriter],
    entries: Vec<PreparedRepEntry>,
    checksum: bool,
) -> Result<()> {
    for e in entries {
        emit_rep_bytes(
            writers, &e.name, &e.bytes, e.dtype, e.layout, e.shape, checksum,
        )?;
    }
    Ok(())
}
