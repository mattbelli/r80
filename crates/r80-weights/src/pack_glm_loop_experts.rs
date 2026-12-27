// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — The routed experts of a GLM-5.4 layer from a FITQ 2.0 folder, split over the ranks of a stage.

//! In the folder gate and up are one matrix, gate's rows first, and every matrix has a code and a unit of its own.

use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail, ensure};

use crate::fitq_folder::{FitqBytes, FitqFolder, FolderRecord};
use crate::gguf_dequant::f32_to_f16;
use crate::pack_fitq::{
    ExpertMatrix, ExpertRole, FitqCodeMeta, FitqExpertLayout, emit_fitq_experts, rank_tiles,
};
use crate::pack_glm_loop::GlmShape;
use crate::stream_writer::StreamingOnecwWriter;

/// The unit of all matrices in a launch. What a matrix's own unit differs from it goes into its output scales.
const UNIT: f32 = 0.125;
/// The scale FITQ stores for a row of zeros.
const ZERO_ROW_SCALE: f32 = 1.0 / 16_384.0;

pub(crate) struct GlmExperts<'a> {
    pub(crate) folder: &'a FitqFolder,
    pub(crate) layer: usize,
    pub(crate) shape: &'a GlmShape,
}

impl GlmExperts<'_> {
    fn name(&self, expert: usize, role: ExpertRole) -> String {
        let matrix = match role {
            ExpertRole::Down => "down",
            ExpertRole::Gate | ExpertRole::Up => "gate_up",
        };
        self.folder.expert_name(self.layer, expert, matrix)
    }

    /// The record of the matrix that holds an expert's `role`.
    fn matrix(&self, expert: usize, role: ExpertRole) -> Result<Packed<'_>> {
        let s = self.shape;
        let shape = match role {
            ExpertRole::Down => [s.hidden, s.moe_inter],
            ExpertRole::Gate | ExpertRole::Up => [2 * s.moe_inter, s.hidden],
        };
        let name = self.name(expert, role);
        Packed::of(self.folder.record(&name)?, shape).with_context(|| name)
    }

    /// Codes of gate, up and down of every expert.
    fn codes(&self) -> Result<Vec<[FitqCodeMeta; 3]>> {
        (0..self.shape.experts)
            .map(|e| {
                let gate_up = self.matrix(e, ExpertRole::Gate)?.code;
                Ok([gate_up, gate_up, self.matrix(e, ExpertRole::Down)?.code])
            })
            .collect()
    }

    /// Bytes of all experts per column of expert width.
    pub(crate) fn bytes_per_width(&self) -> Result<usize> {
        let codes = self.codes()?;
        let tile_bytes: usize = codes.iter().flatten().map(|c| c.tile_bytes).sum();
        Ok(self.shape.hidden * tile_bytes / 256)
    }

    /// Writes the experts, divided over the ranks as `cuts` says for all or for each. Returns how many of their matrices
    /// hold only zeros.
    pub(crate) fn emit(
        &self,
        writers: &mut [StreamingOnecwWriter],
        cuts: &[Vec<(usize, usize)>],
        allow_zeroed: bool,
        checksum: bool,
    ) -> Result<usize> {
        let s = self.shape;
        let codes = self.codes()?;
        let [gate_up, down] = [
            self.matrix(0, ExpertRole::Gate)?,
            self.matrix(0, ExpertRole::Down)?,
        ];
        let layout = FitqExpertLayout {
            dst_experts_prefix: &format!("layers.{}.ffn.experts", self.layer),
            num_experts: s.experts,
            hidden: s.hidden,
            shards: cuts,
            codes: &codes,
            units: [UNIT; 3],
            rot_in_gu: gate_up.rot_in as i32,
            rot_in_down: down.rot_in as i32,
            rot_out: down.rot_out as i32,
            checksum,
        };
        let zeroed = AtomicUsize::new(0);
        emit_fitq_experts(writers, &layout, |e, role| {
            let (name, matrix) = (self.name(e, role), self.matrix(e, role)?);
            let first = if role == ExpertRole::Down {
                &down
            } else {
                &gate_up
            };
            ensure!(
                (matrix.rot_in, matrix.rot_out) == (first.rot_in, first.rot_out),
                "'{name}' is rotated differently from expert 0"
            );
            let bytes = self.folder.read(&name)?;
            let (skip, rows) = match role {
                ExpertRole::Gate => (0, s.moe_inter),
                ExpertRole::Up => (s.moe_inter, s.moe_inter),
                ExpertRole::Down => (0, s.hidden),
            };
            let (svh, zero) = output_scales(&bytes, matrix.shape[0], matrix.unit / UNIT)
                .with_context(|| name.clone())?;
            let part = skip..skip + rows;
            if zero[part.clone()].iter().all(|z| *z) {
                ensure!(
                    allow_zeroed,
                    "'{name}' holds only zeros: the encoder lost this expert, encode the layer again"
                );
                zeroed.fetch_add(1, Ordering::Relaxed);
            }
            Ok(ExpertMatrix {
                trellis: rank_tiles(
                    bytes.part("streams")?,
                    matrix.shape,
                    skip,
                    matrix.code.tile_bytes,
                    role,
                    &cuts[e.min(cuts.len() - 1)],
                )
                .with_context(|| name.clone())?,
                suh: self.input_signs(&matrix).with_context(|| name)?,
                svh: svh[2 * part.start..2 * part.end].to_vec(),
            })
        })?;
        Ok(zeroed.into_inner())
    }

    /// The signs of the inputs, +-1 in FP16.
    fn input_signs(&self, matrix: &Packed<'_>) -> Result<Vec<u8>> {
        let (key, n) = (matrix.sign_in, matrix.shape[1]);
        let record = self.folder.record(key)?;
        ensure!(
            record.kind == "signs" && record.shape == [n] && record.block == Some(matrix.rot_in),
            "'{key}' does not hold {n} input signs"
        );
        let one = |negative| if negative { 0xBC00u16 } else { 0x3C00 };
        Ok(sign_bits(self.folder.read(key)?.part("bits")?, n)?
            .flat_map(|negative| one(negative).to_le_bytes())
            .collect())
    }
}

/// The parameters of a matrix that the kernels need.
struct Packed<'a> {
    shape: [usize; 2],
    code: FitqCodeMeta,
    unit: f32,
    rot_in: usize,
    rot_out: usize,
    sign_in: &'a str,
}

impl<'a> Packed<'a> {
    fn of(record: &'a FolderRecord, shape: [usize; 2]) -> Result<Self> {
        ensure!(
            record.kind == "packed" && record.shape == shape,
            "stored as {} {:?}, expected packed {shape:?}",
            record.kind,
            record.shape
        );
        let (Some(rot_in), Some(rot_out)) = (record.rot_in, record.rot_out) else {
            bail!("no rotation sizes");
        };
        ensure!(
            matches!(rot_in, 128 | 256 | 512 | 1024) && rot_out == 128,
            "rotations of {rot_in} and {rot_out} are not supported"
        );
        let unit = record.unit.context("no unit")? as f32;
        ensure!(unit.is_finite() && unit > 0.0, "unit {unit}");
        Ok(Self {
            shape,
            code: code(record.code.as_deref().context("no code")?)?,
            unit,
            rot_in,
            rot_out,
            sign_in: record.sign_in.as_deref().context("no input signs")?,
        })
    }
}

/// The FITQ 2.0 codes that the kernels can mix within a layer.
fn code(name: &str) -> Result<FitqCodeMeta> {
    let (id, bits_x2) = match name {
        "fq2" => (7, 4),
        "fq2p5" => (8, 5),
        "fq3" => (9, 6),
        "fq3p5" => (3, 7),
        "fq4" => (4, 8),
        _ => bail!("no kernel for the code '{name}'"),
    };
    Ok(FitqCodeMeta {
        id,
        bits_x2,
        tile_bytes: 16 * bits_x2 as usize,
        default_unit: UNIT,
    })
}

fn sign_bits(bits: &[u8], n: usize) -> Result<impl Iterator<Item = bool> + '_> {
    ensure!(
        bits.len() == n.div_ceil(32) * 4,
        "{} bytes for {n} signs",
        bits.len()
    );
    Ok((0..n).map(|i| bits[i / 8] >> (i % 8) & 1 == 1))
}

/// Row scales times `gain` in FP16 with the output signs in their sign bits, and which rows hold only zeros.
fn output_scales(matrix: &FitqBytes, rows: usize, gain: f32) -> Result<(Vec<u8>, Vec<bool>)> {
    let scales = matrix.part("s_row")?.as_chunks::<4>().0;
    ensure!(scales.len() == rows, "{} row scales", scales.len());
    let (mut out, mut zero) = (Vec::with_capacity(rows * 2), Vec::with_capacity(rows));
    for (scale, negative) in scales
        .iter()
        .zip(sign_bits(matrix.part("out_signs")?, rows)?)
    {
        let scale = f32::from_le_bytes(*scale);
        let bits = f32_to_f16(scale * gain);
        ensure!(
            (1..0x7C00).contains(&bits),
            "a row scale of {scale} does not fit FP16"
        );
        zero.push(scale == ZERO_ROW_SCALE);
        out.extend_from_slice(&(bits | u16::from(negative) << 15).to_le_bytes());
    }
    Ok((out, zero))
}
