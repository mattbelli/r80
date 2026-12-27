// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4's picture part. It takes nothing of the cards between pictures: the weights wait in pinned
// CPU RAM, and the work happens in memory borrowed from the text model.

//! Patches of 14 x 14 pixels go through 24 blocks with full attention inside each picture. Then every group of 2 x 2
//! patches becomes a row for the text model. The ranks of a stage divide the heads and the feed-forward widths.
//!
//! The weights of a block cross the bus while the block before it computes. FP16 is enough everywhere: in photos,
//! drawings and screenshots alike the largest number is close to 6,000.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use r80_ops::comm as ops_comm;
use r80_ops::mem as ops_mem;
use r80_ops::norm_hc as ops_norm;
use r80_ops::vision as ops_vision;
use r80_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, OnecatDtype, OnecatRmsNormDesc, OnecatStream,
    OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionRope2dDesc,
    OnecatVisionSdpaDesc, PinnedBuf, Session, Stream,
};
use r80_weights::OnecwFile;
use tracing::info;

use crate::glm_canvas::{GLM_MAX_IMAGE_TOKENS, GLM_MERGE, GLM_PATCH};
use crate::pixtral_vit::{PIXTRAL_CLIP_MEAN, PIXTRAL_CLIP_STD};
use crate::preprocess::{RgbImage, build_rope_2d_tables, pack_rgb_patches};
use crate::tower_types::VisionLinear;

const FP16: usize = 2;
const FP32: usize = 4;
/// Values of a patch: its pixels in three colours. The two frames of a still picture are the same, so the packer added
/// up their weights.
const PIXELS: usize = 3 * GLM_PATCH * GLM_PATCH;
/// Patches of a row for the text model.
const GROUP: usize = GLM_MERGE * GLM_MERGE;
const NORM_EPS: f32 = 1e-5;
const ROPE_THETA: f64 = 10_000.0;
const NO_LIMIT: f32 = 0.0;
/// Fewer rows than this at once would waste the cards.
const ROWS_AT_ONCE: usize = 1024;
/// Threads that read a large tensor from disk.
const LOAD_THREADS: usize = 8;
const LARGE: usize = 1 << 20;

/// A tensor of the file and where its values lie. A vector has one column.
#[derive(Debug, Clone, Copy)]
struct Tensor {
    at: usize,
    end: usize,
    rows: usize,
    cols: usize,
}

/// What of the file goes to the card in one copy.
type Piece = Range<usize>;

/// The file of a rank in pinned memory.
struct Weights {
    bytes: PinnedBuf<u8>,
    tensors: HashMap<String, Tensor>,
}

impl Weights {
    fn open(path: &Path) -> Result<Self> {
        let file = OnecwFile::open(path)?;
        let mut tensors = HashMap::new();
        for t in &file.manifest().tensors {
            let (at, len) = (usize::try_from(t.offset)?, usize::try_from(t.nbytes)?);
            let rows = t.shape.first().map_or(Ok(0), |&d| usize::try_from(d))?;
            let cols = t.shape.get(1).map_or(Ok(1), |&d| usize::try_from(d))?;
            ensure!(
                t.dtype == "fp16" && len == rows * cols * FP16,
                "'{}' is {} {:?}: pack the model again",
                t.name,
                t.dtype,
                t.shape
            );
            let end = at + len;
            let tensor = Tensor {
                at,
                end,
                rows,
                cols,
            };
            tensors.insert(t.name.clone(), tensor);
        }
        let size = tensors.values().map(|t| t.end).max().unwrap_or(0);
        let mut bytes = PinnedBuf::zeroed(size).with_context(|| {
            format!(
                "no room to pin {:.1} GB for the picture part",
                size as f64 / 1e9
            )
        })?;
        for (name, t) in &tensors {
            let threads = if t.end - t.at < LARGE {
                1
            } else {
                LOAD_THREADS
            };
            file.read_tensor_into(name, &mut bytes[t.at..t.end], threads)?;
        }
        Ok(Self { bytes, tensors })
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        let tensor = self.tensors.get(name).copied();
        tensor.with_context(|| format!("the picture part has no '{name}': pack the model again"))
    }

    fn vector(&self, name: &str, len: usize) -> Result<Tensor> {
        let t = self.get(name)?;
        ensure!(
            t.rows == len && t.cols == 1,
            "'{name}' is {} x {}, not {len}",
            t.rows,
            t.cols
        );
        Ok(t)
    }

    fn linear(&self, name: &str, with_bias: bool) -> Result<Linear> {
        let weight = self.get(&format!("{name}.weight"))?;
        let bias = if with_bias {
            Some(self.vector(&format!("{name}.bias"), weight.rows)?)
        } else {
            None
        };
        Ok(Linear { weight, bias })
    }
}

#[derive(Debug, Clone, Copy)]
struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

/// A piece of the weights on the card.
#[derive(Clone, Copy)]
struct Loaded {
    at: usize,
    card: DevicePtr,
}

impl Loaded {
    fn vector(&self, t: Tensor) -> DevicePtr {
        self.card.byte_add(t.at - self.at)
    }

    fn matrix(&self, l: &Linear) -> VisionLinear {
        VisionLinear {
            weight: self.vector(l.weight),
            bias: l.bias.map(|b| self.vector(b)),
            out_features: l.weight.rows as i32,
            in_features: l.weight.cols as i32,
        }
    }
}

struct Block {
    piece: Piece,
    /// Queries, keys and values of this rank's heads.
    heads: [Linear; 3],
    q_norm: Tensor,
    k_norm: Tensor,
    proj: Linear,
    ffn_norm: Tensor,
    gate_up: Linear,
    down: Linear,
    /// Of the block behind this one, or of the merger.
    next_norm: Tensor,
}

struct Merger {
    downsample: Linear,
    proj: Linear,
    norm: [Tensor; 2],
    gate_up: Linear,
    down: Linear,
}

/// Lays parts of the borrowed memory out one after the other.
#[derive(Default)]
struct Layout {
    used: usize,
}

impl Layout {
    fn part(&mut self, bytes: usize) -> usize {
        let at = self.used;
        self.used = (at + bytes).next_multiple_of(256);
        at
    }
}

/// Where things are in the borrowed memory. The merger's parts take the place of the blocks'.
#[derive(Debug, Clone, Copy)]
struct Places {
    normed: usize,   // [patches, hidden]
    summed: usize,   // [patches, hidden]
    residual: usize, // [patches, hidden]
    cos: usize,      // [patches, head / 2] FP32
    sin: usize,      // [patches, head / 2] FP32
    starts: usize,   // [pictures + 1] INT32
    /// Queries, keys, values and what attention returns, [patches, heads, head] each. Or the middle of a feed-forward
    /// block, for `rows` patches at once, or the pixels.
    middle: usize,
    heads: usize,
    rows: usize,
    slots: [usize; 2],
    act: usize,       // [tokens, projection], where `normed` was
    merged: usize,    // [tokens, out], and the middle of the merger for `merge_rows` tokens at once
    projected: usize, // [tokens, out]
    merge_rows: usize,
    matrix: usize,
    bytes: usize,
}

/// Pictures in patches, group by group, on their way to the card. A copy from pinned memory returns at once: a rank
/// that waits for one could hold up the other ranks in the middle of a sum.
struct Staging {
    pixels: PinnedBuf<u8>,
    cos: PinnedBuf<f32>,
    sin: PinnedBuf<f32>,
    starts: PinnedBuf<i32>,
    /// The card has all of it.
    sent: Event,
}

/// One batch on its way through the tower.
struct Run<'a> {
    sess: &'a Session,
    comm: Option<&'a Comm>,
    stream: OnecatStream,
    memory: DeviceMutPtr,
    places: Places,
    patches: usize,
    pictures: usize,
}

impl Run<'_> {
    fn at(&self, place: usize) -> DeviceMutPtr {
        self.memory.byte_add(place)
    }

    fn read(&self, place: usize) -> DevicePtr {
        self.at(place).into()
    }
}

pub struct GlmVisionTower {
    weights: Weights,
    ranks: usize,
    hidden: usize,
    head: usize,
    out: usize,
    embed: Linear,
    first_norm: Tensor,
    blocks: Vec<Block>,
    merger: Merger,
    copies: Stream,
    /// The weights of a slot are there, and the last kernel that reads them is through.
    ready: [Event; 2],
    done: [Event; 2],
    staging: Staging,
}

impl GlmVisionTower {
    /// The part of one of `ranks` ranks, from the file the packer wrote for it. `out` is the width of the text model.
    /// It reads pictures of up to [`GLM_MAX_IMAGE_TOKENS`] tokens together.
    pub fn open(
        sess: &Session,
        path: &Path,
        (rank, ranks): (usize, usize),
        out: usize,
    ) -> Result<Self> {
        let weights = Weights::open(path)?;
        let w = &weights;
        let embed = w.linear("patch_embed", true)?;
        let (hidden, head) = (embed.weight.rows, w.get("blocks.0.q_norm.weight")?.rows);
        ensure!(
            embed.weight.cols == PIXELS && head > 0 && hidden.is_multiple_of(head),
            "a picture part for patches of {} values and heads of {head}",
            embed.weight.cols
        );
        // What the ranks sum up gets its bias once.
        let summed = |name: &str| w.linear(name, rank == 0);
        let depth = (0..)
            .take_while(|l| w.tensors.contains_key(&format!("blocks.{l}.q.weight")))
            .count();
        let blocks = (0..depth)
            .map(|l| {
                let name = |part: &str| format!("blocks.{l}.{part}");
                let next = if l + 1 < depth {
                    format!("blocks.{}.norm1.weight", l + 1)
                } else {
                    "post_norm.weight".into()
                };
                let heads = [
                    w.linear(&name("q"), true)?,
                    w.linear(&name("k"), true)?,
                    w.linear(&name("v"), true)?,
                ];
                let next_norm = w.vector(&next, hidden)?;
                Ok(Block {
                    piece: heads[0].weight.at..next_norm.end,
                    heads,
                    q_norm: w.vector(&name("q_norm.weight"), head)?,
                    k_norm: w.vector(&name("k_norm.weight"), head)?,
                    proj: summed(&name("proj"))?,
                    ffn_norm: w.vector(&name("norm2.weight"), hidden)?,
                    gate_up: w.linear(&name("gate_up"), true)?,
                    down: summed(&name("down"))?,
                    next_norm,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let merger = Merger {
            downsample: w.linear("downsample", true)?,
            proj: w.linear("merger.proj", false)?,
            norm: [
                w.vector("merger.norm.weight", out)?,
                w.vector("merger.norm.bias", out)?,
            ],
            gate_up: w.linear("merger.gate_up", false)?,
            down: w.linear("merger.down", false)?,
        };
        let tower = Self {
            ranks,
            hidden,
            head,
            out,
            embed,
            first_norm: w.vector("blocks.0.norm1.weight", hidden)?,
            blocks,
            merger,
            copies: Stream::new(sess, false)?,
            ready: [Event::new(sess, false)?, Event::new(sess, false)?],
            done: [Event::new(sess, false)?, Event::new(sess, false)?],
            staging: Staging::new(sess, head)?,
            weights,
        };
        tower.check_shapes()?;
        info!(
            rank,
            ranks,
            blocks = depth,
            pinned_mb = tower.weights.bytes.len() / 1_000_000,
            "GLM-5.4 reads pictures"
        );
        Ok(tower)
    }

    fn check_shapes(&self) -> Result<()> {
        let is =
            |l: &Linear, rows: usize, cols: usize| (l.weight.rows, l.weight.cols) == (rows, cols);
        let (hidden, out, m) = (self.hidden, self.out, &self.merger);
        for (l, b) in self.blocks.iter().enumerate() {
            let (mine, width) = (b.heads[0].weight.rows, b.down.weight.cols);
            ensure!(
                mine > 0
                    && mine.is_multiple_of(self.head)
                    && b.heads.iter().all(|h| is(h, mine, hidden))
                    && is(&b.proj, hidden, mine)
                    && is(&b.gate_up, 2 * width, hidden)
                    && b.down.weight.rows == hidden
                    && mine == self.blocks[0].heads[0].weight.rows
                    && width == self.blocks[0].down.weight.cols
                    && b.piece.end > b.piece.start,
                "block {l} of the picture part has matrices that do not fit together"
            );
        }
        let width = m.down.weight.cols;
        ensure!(
            !self.blocks.is_empty()
                && is(&m.downsample, out, GROUP * hidden)
                && is(&m.proj, out, out)
                && is(&m.gate_up, 2 * width, out)
                && m.down.weight.rows == out,
            "the merger of the picture part does not fit rows of {out}"
        );
        Ok(())
    }

    /// Values of a row for the text model.
    pub fn out(&self) -> usize {
        self.out
    }

    /// Memory to borrow for pictures of `tokens` tokens together.
    pub fn memory_for(&self, tokens: usize) -> usize {
        self.places(tokens * GROUP).bytes
    }

    /// Memory for as much as it can read together.
    pub fn most_memory(&self) -> usize {
        self.memory_for(GLM_MAX_IMAGE_TOKENS)
    }

    fn places(&self, patches: usize) -> Places {
        let (block, tokens) = (&self.blocks[0], patches / GROUP);
        let mut l = Layout::default();
        let row = patches * self.hidden * FP16;
        let table = patches * self.head / 2 * FP32;
        let heads = patches * block.heads[0].weight.rows * FP16;
        // Gate and up behind each other, and their product.
        let middle_row = 3 * block.down.weight.cols * FP16;
        let middle_bytes = (4 * heads)
            .max(patches.min(ROWS_AT_ONCE) * middle_row)
            .max(patches * PIXELS * (1 + FP16) + 512);
        let largest = self.blocks.iter().map(|b| b.piece.len()).max();
        let slot = largest.unwrap_or(0).max(self.embed_piece().len());
        let (normed, summed, residual) = (l.part(row), l.part(row), l.part(row));
        let (cos, sin) = (l.part(table), l.part(table));
        let starts = l.part((tokens + 1) * 4);
        let middle = l.part(middle_bytes);
        let slots = [l.part(slot), l.part(slot)];
        let blocks_end = l.used;

        let m = &self.merger;
        let (rows, width) = (tokens * self.out * FP16, m.down.weight.cols * FP16);
        let mut l = Layout::default();
        let act = l.part(row.max(tokens * width));
        let merged_bytes = rows.max(tokens.min(ROWS_AT_ONCE) * 2 * width);
        let (merged, projected) = (l.part(merged_bytes), l.part(rows));
        let pieces = self.merger_pieces();
        let matrix = l.part(pieces.iter().map(Range::len).max().unwrap_or(0));
        Places {
            normed,
            summed,
            residual,
            cos,
            sin,
            starts,
            middle,
            heads: heads.next_multiple_of(256),
            rows: (middle_bytes / middle_row).clamp(1, patches.max(1)),
            slots,
            act,
            merged,
            projected,
            merge_rows: (merged_bytes / (2 * width)).clamp(1, tokens.max(1)),
            matrix,
            bytes: blocks_end.max(l.used),
        }
    }

    fn embed_piece(&self) -> Piece {
        self.embed.weight.at..self.first_norm.end
    }

    fn merger_pieces(&self) -> [Piece; 4] {
        let m = &self.merger;
        let end = |l: &Linear| l.bias.map_or(l.weight.end, |b| b.end);
        [
            m.downsample.weight.at..end(&m.downsample),
            m.proj.weight.at..m.norm[1].end,
            m.gate_up.weight.at..m.gate_up.weight.end,
            m.down.weight.at..m.down.weight.end,
        ]
    }

    /// Queues the copy of a piece into one of the two slots, for when nothing reads what is in there.
    fn bring(&self, piece: &Piece, slot: usize, run: &Run<'_>) -> Result<()> {
        let stream = self.copies.raw();
        ops_mem::stream_wait_event(stream, &self.done[slot])?;
        ops_mem::memcpy_h2d_ptr_async(
            run.at(run.places.slots[slot]),
            self.weights.bytes.as_device_ptr().byte_add(piece.start),
            piece.len(),
            stream,
        )?;
        ops_mem::event_record(&self.ready[slot], stream)
    }

    /// Kernels queued from now on find the piece in its slot.
    fn loaded(&self, piece: &Piece, slot: usize, run: &Run<'_>) -> Result<Loaded> {
        ops_mem::stream_wait_event(run.stream, &self.ready[slot])?;
        Ok(Loaded {
            at: piece.start,
            card: run.read(run.places.slots[slot]),
        })
    }

    /// Turns pictures, whose sides are multiples of 28 pixels, into rows of the text model: `[tokens, out]` FP16, one
    /// picture behind the other. The rows are somewhere in the `borrowed` bytes at `memory`. Waits for nothing.
    pub fn encode(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        pictures: &[&RgbImage],
        (memory, borrowed): (DeviceMutPtr, usize),
        stream: OnecatStream,
    ) -> Result<(DevicePtr, usize)> {
        let patches = self.staging.fill(pictures, self.head)?;
        let places = self.places(patches);
        ensure!(
            patches > 0 && places.bytes <= borrowed,
            "pictures of {} tokens need {} bytes of memory, there are {borrowed}",
            patches / GROUP,
            places.bytes
        );
        let run = Run {
            sess,
            comm: (self.ranks > 1).then_some(comm).flatten(),
            stream,
            memory,
            places,
            patches,
            pictures: pictures.len(),
        };
        ensure!(
            self.ranks == 1 || run.comm.is_some(),
            "{} ranks without a way to sum up",
            self.ranks
        );
        // What ran before may still use the borrowed memory.
        for done in &self.done {
            ops_mem::event_record(done, stream)?;
        }
        self.bring(&self.embed_piece(), 1, &run)?;
        self.bring(&self.blocks[0].piece, 0, &run)?;
        self.embed_patches(&run)?;
        for (l, block) in self.blocks.iter().enumerate() {
            let slot = l % 2;
            if let Some(next) = self.blocks.get(l + 1) {
                self.bring(&next.piece, 1 - slot, &run)?;
            }
            let card = self.loaded(&block.piece, slot, &run)?;
            self.attention(block, &card, &run)?;
            self.feed_forward(block, &card, &run)?;
            ops_mem::event_record(&self.done[slot], stream)?;
        }
        Ok((self.merge(&run)?, patches / GROUP))
    }

    fn embed_patches(&self, run: &Run<'_>) -> Result<()> {
        let (p, stream, pixels) = (&run.places, run.stream, run.at(run.places.middle));
        let table = run.patches * self.head / 2 * FP32;
        let from = &self.staging;
        for (to, from, bytes) in [
            (run.at(p.cos), from.cos.as_device_ptr(), table),
            (run.at(p.sin), from.sin.as_device_ptr(), table),
            (
                run.at(p.starts),
                from.starts.as_device_ptr(),
                (run.pictures + 1) * 4,
            ),
            (pixels, from.pixels.as_device_ptr(), run.patches * PIXELS),
        ] {
            ops_mem::memcpy_h2d_ptr_async(to, from, bytes, stream)?;
        }
        ops_mem::event_record(&self.staging.sent, stream)?;
        let values = pixels.byte_add((run.patches * PIXELS).next_multiple_of(256));
        let patchify = OnecatVisionPatchifyDesc {
            src_rgb_u8: DevicePtr::from(pixels).as_typed_ptr::<u8>(),
            dst_fp16: values.as_mut_ptr(),
            num_patches: run.patches as i32,
            patch_dim: PIXELS as i32,
            mean_r: PIXTRAL_CLIP_MEAN[0],
            mean_g: PIXTRAL_CLIP_MEAN[1],
            mean_b: PIXTRAL_CLIP_MEAN[2],
            std_r: PIXTRAL_CLIP_STD[0],
            std_g: PIXTRAL_CLIP_STD[1],
            std_b: PIXTRAL_CLIP_STD[2],
            dst_channel_first: true,
        };
        ops_vision::normalize_patchify_fp16(&patchify, stream)?;
        let card = self.loaded(&self.embed_piece(), 1, run)?;
        let residual = run.at(p.residual);
        self.multiply(
            &card.matrix(&self.embed),
            values.into(),
            residual,
            run.patches,
            run,
        )?;
        let norm = OnecatRmsNormDesc {
            input: residual.as_mut_ptr(),
            weight: card.vector(self.first_norm).as_ptr(),
            output: run.at(p.normed).as_mut_ptr(),
            num_tokens: run.patches as i32,
            hidden_size: self.hidden as i32,
            eps: NORM_EPS,
            ..Default::default()
        };
        ops_norm::rms_norm_fp16(&norm, stream)?;
        ops_mem::event_record(&self.done[1], stream)
    }

    fn multiply(
        &self,
        matrix: &VisionLinear,
        input: DevicePtr,
        output: DeviceMutPtr,
        rows: usize,
        run: &Run<'_>,
    ) -> Result<()> {
        matrix.forward(run.sess, input, output, rows as i32, 0.0, run.stream)
    }

    fn sum(&self, values: DeviceMutPtr, count: usize, run: &Run<'_>) -> Result<()> {
        let Some(comm) = run.comm else {
            return Ok(());
        };
        let fp16 = OnecatDtype::ONECAT_DTYPE_FP16;
        ops_comm::all_reduce(comm, values.into(), values, count, fp16, run.stream)
    }

    /// Sums what a block returns over the ranks and adds it to the residual stream. The normed stream takes its place.
    fn end_block(&self, output: usize, norm: DevicePtr, run: &Run<'_>) -> Result<()> {
        self.sum(run.at(output), run.patches * self.hidden, run)?;
        let desc = OnecatRmsNormDesc {
            hidden_inout: run.at(output).as_mut_ptr(),
            residual_inout: run.at(run.places.residual).as_mut_ptr(),
            weight: norm.as_ptr(),
            num_tokens: run.patches as i32,
            hidden_size: self.hidden as i32,
            eps: NORM_EPS,
            ..Default::default()
        };
        ops_norm::fused_add_rms_norm_fp16(&desc, run.stream)
    }

    /// From `normed` to `summed`.
    fn attention(&self, block: &Block, card: &Loaded, run: &Run<'_>) -> Result<()> {
        let (p, patches) = (&run.places, run.patches as i32);
        let place = |i: usize| run.at(p.middle + i * p.heads);
        for (i, matrix) in block.heads.iter().enumerate() {
            let matrix = card.matrix(matrix);
            self.multiply(&matrix, run.read(p.normed), place(i), run.patches, run)?;
        }
        let heads = (block.heads[0].weight.rows / self.head) as i32;
        let turn = OnecatVisionRope2dDesc {
            q_inout: place(0).as_mut_ptr(),
            k_inout: place(1).as_mut_ptr(),
            rotary_pos_cos: run.read(p.cos).as_typed_ptr::<f32>(),
            rotary_pos_sin: run.read(p.sin).as_typed_ptr::<f32>(),
            q_norm: card.vector(block.q_norm).as_ptr(),
            k_norm: card.vector(block.k_norm).as_ptr(),
            total_tokens: patches,
            num_heads: heads,
            head_dim: self.head as i32,
            norm_eps: NORM_EPS,
            neox_style: true,
        };
        ops_vision::rope_2d_fp16(&turn, run.stream)?;
        let look = OnecatVisionSdpaDesc {
            q: place(0).as_mut_ptr(),
            k: place(1).as_mut_ptr(),
            v: place(2).as_mut_ptr(),
            cu_seqlens: run.read(p.starts).as_typed_ptr::<i32>(),
            output: place(3).as_mut_ptr(),
            total_tokens: patches,
            num_images: run.pictures as i32,
            num_heads: heads,
            head_dim: self.head as i32,
            softmax_scale: 1.0 / (self.head as f32).sqrt(),
        };
        ops_vision::varlen_sdpa_fp16(&look, run.stream)?;
        let proj = card.matrix(&block.proj);
        self.multiply(&proj, place(3).into(), run.at(p.summed), run.patches, run)?;
        self.end_block(p.summed, card.vector(block.ffn_norm), run)
    }

    /// From `summed` back to `normed`.
    fn feed_forward(&self, block: &Block, card: &Loaded, run: &Run<'_>) -> Result<()> {
        let (p, row) = (&run.places, self.hidden * FP16);
        let width = block.down.weight.cols;
        let (gate_up, down) = (card.matrix(&block.gate_up), card.matrix(&block.down));
        let act = run.at(p.middle + p.rows * 2 * width * FP16);
        for first in (0..run.patches).step_by(p.rows) {
            let rows = p.rows.min(run.patches - first);
            let input = run.read(p.summed + first * row);
            self.multiply(&gate_up, input, run.at(p.middle), rows, run)?;
            self.activate(run.read(p.middle), act, rows, width, run)?;
            let output = run.at(p.normed + first * row);
            self.multiply(&down, act.into(), output, rows, run)?;
        }
        self.end_block(p.normed, card.vector(block.next_norm), run)
    }

    fn activate(
        &self,
        gate_up: DevicePtr,
        output: DeviceMutPtr,
        rows: usize,
        width: usize,
        run: &Run<'_>,
    ) -> Result<()> {
        let (rows, width) = (rows as i32, width as i32);
        ops_norm::silu_and_mul_fp16(gate_up, output, rows, width, NO_LIMIT, run.stream)
    }

    /// From the normed patches to rows of the text model. The large matrices come one after the other.
    fn merge(&self, run: &Run<'_>) -> Result<DevicePtr> {
        let (p, m, stream) = (&run.places, &self.merger, run.stream);
        let tokens = run.patches / GROUP;
        let fetch = |piece: &Piece| {
            let to = run.at(p.matrix);
            let from = self.weights.bytes.as_device_ptr().byte_add(piece.start);
            ops_mem::memcpy_h2d_ptr_async(to, from, piece.len(), stream)?;
            anyhow::Ok(Loaded {
                at: piece.start,
                card: to.into(),
            })
        };
        let pieces = self.merger_pieces();
        let (merged, projected, act) = (run.at(p.merged), run.at(p.projected), run.at(p.act));

        // The patches of a group already lie behind each other: they are the row that a convolution would see.
        let matrix = fetch(&pieces[0])?.matrix(&m.downsample);
        self.multiply(&matrix, run.read(p.normed), merged, tokens, run)?;
        let card = fetch(&pieces[1])?;
        self.multiply(&card.matrix(&m.proj), merged.into(), projected, tokens, run)?;
        let norm = OnecatVisionLayerNormDesc {
            input: projected.as_mut_ptr(),
            residual_in: std::ptr::null(),
            gamma: card.vector(m.norm[0]).as_ptr(),
            beta: card.vector(m.norm[1]).as_ptr(),
            output: projected.as_mut_ptr(),
            residual_out: std::ptr::null_mut(),
            num_tokens: tokens as i32,
            hidden_size: self.out as i32,
            eps: NORM_EPS,
        };
        ops_vision::layernorm_fp16(&norm, stream)?;
        let count = (tokens * self.out) as i64;
        ops_vision::gelu_erf_fp16(projected.into(), projected, count, stream)?;

        let width = m.down.weight.cols;
        let matrix = fetch(&pieces[2])?.matrix(&m.gate_up);
        for first in (0..tokens).step_by(p.merge_rows) {
            let rows = p.merge_rows.min(tokens - first);
            let input = run.read(p.projected + first * self.out * FP16);
            self.multiply(&matrix, input, merged, rows, run)?;
            let output = run.at(p.act + first * width * FP16);
            self.activate(merged.into(), output, rows, width, run)?;
        }
        let matrix = fetch(&pieces[3])?.matrix(&m.down);
        self.multiply(&matrix, act.into(), merged, tokens, run)?;
        self.sum(merged, tokens * self.out, run)?;
        Ok(merged.into())
    }
}

impl Staging {
    fn new(sess: &Session, head: usize) -> Result<Self> {
        let patches = GLM_MAX_IMAGE_TOKENS * GROUP;
        Ok(Self {
            pixels: PinnedBuf::zeroed(patches * PIXELS)?,
            cos: PinnedBuf::zeroed(patches * head / 2)?,
            sin: PinnedBuf::zeroed(patches * head / 2)?,
            starts: PinnedBuf::zeroed(patches + 1)?,
            sent: Event::new(sess, false)?,
        })
    }

    /// Cuts pictures into patches and says how many there are.
    fn fill(&mut self, pictures: &[&RgbImage], head: usize) -> Result<usize> {
        let mut pixels = Vec::new();
        let grids = pictures
            .iter()
            .map(|p| pack_rgb_patches(p, GLM_PATCH, 1, GLM_MERGE, true, &mut pixels))
            .collect::<Result<Vec<_>>>()?;
        let tables = build_rope_2d_tables(&grids, head, GLM_MERGE, ROPE_THETA, true)?;
        ensure!(
            pixels.len() <= self.pixels.len(),
            "pictures of {} tokens at once, the tower takes {GLM_MAX_IMAGE_TOKENS}",
            tables.total_tokens / GROUP
        );
        self.sent.sync()?;
        self.pixels[..pixels.len()].copy_from_slice(&pixels);
        self.cos[..tables.cos.len()].copy_from_slice(&tables.cos);
        self.sin[..tables.sin.len()].copy_from_slice(&tables.sin);
        self.starts[..tables.cu_seqlens.len()].copy_from_slice(&tables.cu_seqlens);
        Ok(tables.total_tokens)
    }
}
