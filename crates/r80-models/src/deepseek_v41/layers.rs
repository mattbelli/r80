// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 layer in three parts (attention, experts, close) and the
// two-half pass for long prompt steps.
//
// Each part ends where the cards add up their shares. A prompt step in halves runs the parts of
// both halves of its rows in turn: while the sums of one half travel between the cards on
// `Halves::exchange`, the cards compute the other half. For every layer the second half finds
// the key/value state of the first, exactly like two prompt steps one after the other.

use std::sync::Arc;

use anyhow::Result;
use r80_ops::mem as ops_mem;
use r80_ops::mhc as ops_mhc;
use r80_ops::spec as ops_spec;
use r80_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatHcCollapseExpandDesc, OnecatStream,
    Session, Stream,
};

use crate::{GraphCaptureDims, StepInput};

use super::DeepseekV41Rank;
use super::profile::ProfileBucket;
use super::types::DSV41_RMS_EPS;

/// Fewest rows of a step that runs in halves: below it, reading the expert weights twice costs
/// more than the hidden exchange time.
const MIN_ROWS_IN_HALVES: i32 = 384;
/// The drafter's context rows of one step (`DSPARK_AUX_MAX_TOKS`) use the per-half buffers too.
const MIN_PART_ROWS: usize = 512;

/// Image and text spans of a step: first row, rows, is image.
type ImageRuns = Vec<(i32, i32, bool)>;

/// Buffers that share memory because their users never run at the same time.
///
/// ```text
/// | workspace              | q_full | attn_out |   Engram gate, attention
/// | idx_scores | blk_max | |                       indexer (while nothing uses the workspace)
/// | moe_workspace                 | moe_out_fp32 | experts (and sum_experts before next attn)
/// ```
pub(super) struct SharedBuffers {
    pub(super) workspace: DeviceBuffer,
    pub(super) q_full: DeviceBuffer,
    pub(super) attn_out: DeviceBuffer,
    pub(super) moe_workspace: DeviceBuffer,
    pub(super) moe_out_fp32: DeviceBuffer,
    pub(super) idx_scores: DeviceBuffer,
    pub(super) idx_blk_max: DeviceBuffer,
}

impl SharedBuffers {
    pub(super) fn alloc(
        sess: &Session,
        workspace: usize,
        moe_ws_need: usize,
        moe_out_bytes: usize,
        q_bytes: usize,
        score_bytes: usize,
        blk_max_bytes: usize,
    ) -> Result<Self> {
        let q_bytes = q_bytes.next_multiple_of(256);
        let blk_max_at = score_bytes.next_multiple_of(256);
        let moe_out_bytes = moe_out_bytes.next_multiple_of(256);
        let workspace = workspace
            .max(blk_max_at + blk_max_bytes)
            .next_multiple_of(256);
        let total =
            (workspace + 2 * q_bytes).max(moe_ws_need.next_multiple_of(256) + moe_out_bytes);
        let moe_ws_bytes = total - moe_out_bytes;
        let all = Arc::new(sess.alloc_buffer(total)?);
        let part = |offset, nbytes| DeviceBuffer::part_of(&all, offset, nbytes);
        Ok(Self {
            workspace: part(0, workspace)?,
            q_full: part(workspace, q_bytes)?,
            attn_out: part(workspace + q_bytes, q_bytes)?,
            moe_workspace: part(0, moe_ws_bytes)?,
            moe_out_fp32: part(moe_ws_bytes, moe_out_bytes)?,
            idx_scores: part(0, score_bytes)?,
            idx_blk_max: part(blk_max_at, blk_max_bytes)?,
        })
    }
}

/// Stream, events and row ranges of prompt steps in halves.
pub(super) struct Halves {
    enabled: bool,
    part_rows: usize,
    exchange: Stream,
    computed: [Event; 2],
    summed: [Event; 2],
    inner: [Event; 2],
    d_query_start_loc: DeviceBuffer, // [2, max_batch + 1] i32
    staged_rows: i32,                // rows of the step the ranges were uploaded for
    image_runs: [ImageRuns; 2],
    current: Option<usize>,
    first_row: usize,
}

/// Rows of the first half, a multiple of 64 so that no kernel tile crosses into the second.
const fn first_half_rows(num_tokens: i32) -> i32 {
    (num_tokens / 2 + 63) & !63
}

/// Sequence row ranges as each half sees them, both counted from the half's own first row.
fn half_ranges(query_start_loc: &[i32], split: i32) -> Vec<i32> {
    let first = query_start_loc.iter().map(|&q| q.min(split));
    let second = query_start_loc.iter().map(|&q| (q - split).max(0));
    first.chain(second).collect()
}

/// The spans of a step as the half of rows `first..first + rows` sees them.
fn runs_of_half(runs: &[(i32, i32, bool)], first: i32, rows: i32) -> ImageRuns {
    let clip = |row: i32| (row - first).clamp(0, rows);
    runs.iter()
        .map(|&(start, len, image)| (clip(start), clip(start + len) - clip(start), image))
        .filter(|&(_, len, _)| len > 0)
        .collect()
}

impl Halves {
    /// True when long prompt steps of this plan run in halves.
    pub(super) fn wanted(tp_size: usize, dcp_size: usize, pp_size: usize) -> bool {
        tp_size == 3
            && dcp_size == 1
            && pp_size == 1
            && std::env::var("ONECAT_DSV41_HALVES").map_or(true, |v| v != "0")
    }

    /// Rows of the buffers that only live inside one part of a layer.
    pub(super) fn part_rows(enabled: bool, max_step_tokens: usize) -> usize {
        let half = first_half_rows(max_step_tokens as i32) as usize;
        if enabled {
            half.max(MIN_PART_ROWS).min(max_step_tokens)
        } else {
            max_step_tokens
        }
    }

    pub(super) fn new(
        sess: &Session,
        enabled: bool,
        part_rows: usize,
        max_batch: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let event = || Event::new(sess, false);
        Ok(Self {
            enabled,
            part_rows,
            exchange: Stream::new(sess, true)?,
            computed: [event()?, event()?],
            summed: [event()?, event()?],
            inner: [event()?, event()?],
            d_query_start_loc: sess.alloc_zeroed(2 * (max_batch + 1) * 4, stream)?,
            staged_rows: 0,
            image_runs: [Vec::new(), Vec::new()],
            current: None,
            first_row: 0,
        })
    }

    /// The exchange stream, for work beside a step that does not run in halves.
    pub(super) fn idle_stream(&self) -> OnecatStream {
        self.exchange.raw()
    }

    /// Runs `sums` on the exchange stream after the work queued on `stream`, without waiting.
    fn send_sums<T>(
        &self,
        half: usize,
        stream: OnecatStream,
        sums: impl FnOnce(OnecatStream) -> Result<T>,
    ) -> Result<T> {
        ops_mem::event_record(&self.computed[half], stream)?;
        ops_mem::stream_wait_event(self.exchange.raw(), &self.computed[half])?;
        let out = sums(self.exchange.raw())?;
        ops_mem::event_record(&self.summed[half], self.exchange.raw())?;
        Ok(out)
    }

    /// True when a step or half of `rows` rows fits the buffers of one part.
    pub(super) fn fits(&self, rows: i32) -> bool {
        rows as usize <= self.part_rows
    }

    /// True when the rows that run now are all rows of the step.
    pub(super) fn is_whole(&self) -> bool {
        self.current.is_none()
    }

    fn enter(&mut self, half: usize, split: i32) {
        self.current = Some(half);
        self.first_row = half * split as usize;
    }

    fn leave(&mut self) {
        self.current = None;
        self.first_row = 0;
    }

    /// An exchange inside a part. In halves it queues behind the sums of the other half, because
    /// the cards share one set of staging buffers.
    pub(super) fn exchange_inside<T>(
        &self,
        stream: OnecatStream,
        exchange: impl FnOnce(OnecatStream) -> Result<T>,
    ) -> Result<T> {
        if self.current.is_none() {
            return exchange(stream);
        }
        ops_mem::event_record(&self.inner[0], stream)?;
        ops_mem::stream_wait_event(self.exchange.raw(), &self.inner[0])?;
        let out = exchange(self.exchange.raw())?;
        ops_mem::event_record(&self.inner[1], self.exchange.raw())?;
        ops_mem::stream_wait_event(stream, &self.inner[1])?;
        Ok(out)
    }
}

/// What the parts of a layer need to know about their step.
#[derive(Clone, Copy)]
pub(super) struct LayerStep<'a> {
    pub(super) sess: &'a Session,
    pub(super) comm: Option<&'a Comm>,
    pub(super) dims: GraphCaptureDims,
    pub(super) end_layer: usize,
    /// Nobody reads what the last layer hands on, only the context it writes.
    pub(super) stops_early: bool,
    pub(super) stream: OnecatStream,
}

impl LayerStep<'_> {
    /// True when the step is over as soon as the attention of layer `li` has written its context.
    pub(super) fn ends_after_attention(&self, li: usize) -> bool {
        self.stops_early && li + 1 == self.end_layer
    }
}

impl DeepseekV41Rank {
    /// Address of a row of a per-row buffer, counted from the first row of the running half.
    #[inline]
    pub(super) fn row_ptr(&self, buf: &DeviceBuffer, row_bytes: usize, row: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(buf, (self.halves.first_row + row) * row_bytes)
    }

    #[inline]
    pub(super) fn row_mut(&self, buf: &DeviceBuffer, row_bytes: usize, row: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(buf, (self.halves.first_row + row) * row_bytes)
    }

    #[inline]
    pub(super) fn hidden_row_bytes(&self) -> usize {
        (self.hc_count as usize) * (self.hidden_size as usize) * 4
    }

    #[inline]
    pub(super) fn hidden_rows(&self) -> *mut f32 {
        self.row_mut(&self.d_hidden_fp32, self.hidden_row_bytes(), 0)
            .as_typed_mut_ptr::<f32>()
    }

    #[inline]
    pub(super) fn post_rows(&self) -> *mut f32 {
        self.row_mut(&self.d_post_fp32, 16, 0)
            .as_typed_mut_ptr::<f32>()
    }

    #[inline]
    pub(super) fn comb_rows(&self) -> *mut f32 {
        self.row_mut(&self.d_comb_fp32, 64, 0)
            .as_typed_mut_ptr::<f32>()
    }

    #[inline]
    pub(super) fn block_out_fp16_rows(&self) -> DeviceMutPtr {
        self.row_mut(&self.d_block_out_fp16, (self.hidden_size as usize) * 2, 0)
    }

    #[inline]
    pub(super) fn block_out_fp32_rows(&self) -> DeviceMutPtr {
        self.row_mut(&self.d_block_out_fp32, (self.hidden_size as usize) * 4, 0)
    }

    #[inline]
    pub(super) fn position_rows(&self, row: usize) -> *const i32 {
        self.row_ptr(&self.step_io.d_positions, 4, row)
            .as_typed_ptr::<i32>()
    }

    #[inline]
    pub(super) fn token_to_seq_rows(&self, row: usize) -> *const i32 {
        self.row_ptr(&self.step_io.d_token_to_seq, 4, row)
            .as_typed_ptr::<i32>()
    }

    #[inline]
    pub(super) fn query_start_loc(&self) -> *const i32 {
        match self.halves.current {
            Some(half) => DevicePtr::from_buf_offset(
                &self.halves.d_query_start_loc,
                half * (self.step_io.max_batch + 1) * 4,
            ),
            None => DevicePtr::from_buf(&self.step_io.d_query_start_loc),
        }
        .as_typed_ptr::<i32>()
    }

    /// Uploads the row ranges of both halves when the prompt step can run in halves.
    pub(super) fn stage_halves(&mut self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        self.halves.staged_rows = 0;
        if !self.halves.enabled || input.is_pure_decode || input.num_tokens < MIN_ROWS_IN_HALVES {
            return Ok(());
        }
        let split = first_half_rows(input.num_tokens);
        self.halves.image_runs = [
            runs_of_half(&self.step_image_runs, 0, split),
            runs_of_half(&self.step_image_runs, split, input.num_tokens - split),
        ];
        let row = self.step_io.max_batch + 1;
        let used = input.query_start_loc.len().min(row);
        let ranges = half_ranges(&input.query_start_loc[..used], split);
        let mut both = vec![0i32; 2 * row];
        both[..used].copy_from_slice(&ranges[..used]);
        both[row..row + used].copy_from_slice(&ranges[used..]);
        self.halves
            .d_query_start_loc
            .copy_from_host_slice(&both, stream)?;
        self.halves.staged_rows = input.num_tokens;
        Ok(())
    }

    #[inline]
    pub(super) fn runs_in_halves(&self, num_tokens: i32) -> bool {
        num_tokens >= MIN_ROWS_IN_HALVES && num_tokens == self.halves.staged_rows
    }

    /// Image and text spans among the rows that run now, empty for steps without images.
    #[inline]
    pub(super) fn image_runs(&self) -> &[(i32, i32, bool)] {
        match self.halves.current {
            Some(half) if !self.step_image_runs.is_empty() => &self.halves.image_runs[half],
            _ => &self.step_image_runs,
        }
    }

    /// The layers of a prompt step in two halves of its rows.
    pub(super) fn forward_layers_in_halves(&mut self, step: &LayerStep<'_>) -> Result<()> {
        let done = self.run_halves(step);
        self.halves.leave();
        done
    }

    fn run_halves(&mut self, step: &LayerStep<'_>) -> Result<()> {
        let split = first_half_rows(step.dims.num_tokens);
        let rows = [split, step.dims.num_tokens - split];
        let steps = rows.map(|num_tokens| LayerStep {
            dims: GraphCaptureDims {
                num_tokens,
                ..step.dims
            },
            ..*step
        });
        let stream = step.stream;
        // The list of a sequence's blocks covers the whole step, so both halves share it.
        let mut blocks_listed = false;
        let mut out_fp32 = false;
        for li in 0..step.end_layer {
            for (half, part) in steps.iter().enumerate() {
                self.halves.enter(half, split);
                if li > 0 {
                    ops_mem::stream_wait_event(stream, &self.halves.summed[half])?;
                    self.close_layer(li - 1, part, out_fp32, true)?;
                }
                self.run_attention_part(li, part, true, &mut blocks_listed)?;
                if step.ends_after_attention(li) {
                    continue;
                }
                self.halves.send_sums(half, stream, |exchange| {
                    self.sum_attention(part.comm, rows[half], exchange)
                })?;
            }
            if step.ends_after_attention(li) {
                return Ok(());
            }
            for (half, part) in steps.iter().enumerate() {
                self.halves.enter(half, split);
                ops_mem::stream_wait_event(stream, &self.halves.summed[half])?;
                self.run_experts_part(li, part, true)?;
                out_fp32 = self.halves.send_sums(half, stream, |exchange| {
                    self.sum_experts(part.comm, &self.layers[li].moe, rows[half], exchange)
                })?;
            }
        }
        for (half, part) in steps.iter().enumerate() {
            self.halves.enter(half, split);
            ops_mem::stream_wait_event(stream, &self.halves.summed[half])?;
            self.close_layer(step.end_layer - 1, part, out_fp32, true)?;
        }
        Ok(())
    }

    /// True when the end of layer `li` already prepares the attention input of the next layer.
    fn joins_next_attention(&self, li: usize, step: &LayerStep<'_>) -> bool {
        li + 1 < step.end_layer && self.layers[li + 1].engram.is_none()
    }

    /// Engram gate, drafter features, residual mix and attention of layer `li`.
    pub(super) fn run_attention_part(
        &self,
        li: usize,
        step: &LayerStep<'_>,
        input_ready: bool,
        blocks_listed: &mut bool,
    ) -> Result<()> {
        let layer = &self.layers[li];
        let num_tokens = step.dims.num_tokens;
        let stream = step.stream;
        // ---- Optional Engram Residual Gate (layers 1 & 14, BEFORE mHC) ----
        if let Some(engram) = &layer.engram {
            let t_eng = self.layer_profiler.as_ref().and_then(|p| p.mark(stream));
            self.run_engram(step.sess, step.comm, engram, num_tokens, stream)?;
            if let Some(p) = &self.layer_profiler {
                p.record_span(ProfileBucket::Engram, t_eng, stream);
            }
        }

        // ---- Optional DSpark5 Target Aux Feature Capture (BEFORE layers 37, 38, 39) ----
        // In halves the second one captures the rows of both: the first has not gone on yet.
        if (37..=39).contains(&layer.global_id)
            && self.halves.current != Some(0)
            && let Some(dspark) = &self.dspark
            && dspark.aux_capture_count > 0
        {
            let src_idx = if dspark.aux_capture_direct {
                DevicePtr::null()
            } else {
                DevicePtr::from_buf(&dspark.d_aux_src_idx)
            };
            ops_spec::tensor_aux_capture_fp16(
                DevicePtr::from_buf(&self.d_hidden_fp32),
                src_idx,
                DeviceMutPtr::from_buf(&dspark.d_aux_cat),
                dspark.aux_capture_count,
                (layer.global_id - 37) as i32,
                self.hidden_size,
                stream,
            )?;
        }

        // ---- Pre-Attention Delayed mHC: mixes -> (d_pre_b, d_post, d_comb), collapse(d_pre_a) ----
        if !input_ready || li == 0 || layer.engram.is_some() {
            let t_mhc0 = self.layer_profiler.as_ref().and_then(|p| p.mark(stream));
            self.run_mhc_mixes(
                &layer.hc_attn,
                self.row_mut(&self.d_pre_b, 16, 0),
                num_tokens,
                stream,
            )?;
            ops_mhc::hc_collapse_norm_fp16(
                &OnecatHcCollapseExpandDesc {
                    hidden_fp32: self.hidden_rows(),
                    pre_fp32: self.row_ptr(&self.d_pre_a, 16, 0).as_typed_ptr::<f32>(),
                    norm_w_fp16: layer.attn_norm.as_ptr(),
                    out_fp16: self.d_block_in.as_mut_ptr(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    eps: DSV41_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?;
            if let Some(p) = &self.layer_profiler {
                p.record_span(ProfileBucket::Mhc, t_mhc0, stream);
            }
        }

        // ---- MLA Attention (Q/KV + Compressor + Indexer + Window Ring/DCP INT8 Attn + wo_a/wo_b) ----
        self.run_layer_attention(
            step.sess,
            step.comm,
            layer,
            step.dims.num_seqs,
            num_tokens,
            step.dims.max_q_len,
            step.dims.max_kv_len,
            step.dims.max_blocks_per_seq,
            1.0f32 / (self.head_dim as f32).sqrt(),
            blocks_listed,
            stream,
        )
    }

    /// Residual mix after attention and the experts of layer `li`, without the sum over cards.
    /// `summed` is false when the mix itself adds up the attention output (2 or 4 cards).
    pub(super) fn run_experts_part(
        &self,
        li: usize,
        step: &LayerStep<'_>,
        summed: bool,
    ) -> Result<()> {
        let layer = &self.layers[li];
        let num_tokens = step.dims.num_tokens;
        let stream = step.stream;
        // ---- Fused Post-Attention 1-RTT LL AR + FP32 mHC Transition ----
        let t_mhc1 = self.layer_profiler.as_ref().and_then(|p| p.mark(stream));
        self.run_mhc_transition(
            if summed { None } else { step.comm },
            self.block_out_fp16_rows().into(),
            self.row_ptr(&self.d_pre_b, 16, 0),
            layer.ffn_norm,
            &layer.hc_ffn,
            self.row_mut(&self.d_pre_a, 16, 0),
            num_tokens,
            false,
            stream,
        )?;
        if let Some(p) = &self.layer_profiler {
            p.record_span(ProfileBucket::Mhc, t_mhc1, stream);
        }

        // ---- 384-choose-6 FITQ / MXFP4 MoE + Async-Overlapped FP8 Shared Expert ----
        self.run_moe_block(
            step.sess,
            step.comm,
            &layer.moe,
            self.num_experts,
            self.top_k,
            num_tokens,
            (num_tokens as usize) * (self.hidden_size as usize),
            true,
            stream,
        )?;
        Ok(())
    }

    /// Adds the expert output of layer `li` to the residual streams, fused with the next
    /// layer's attention mix where no Engram gate stands between them. `summed` is false when
    /// the mix itself adds up the expert output, see `close_sums_experts`.
    pub(super) fn close_layer(
        &self,
        li: usize,
        step: &LayerStep<'_>,
        out_fp32: bool,
        summed: bool,
    ) -> Result<()> {
        let num_tokens = step.dims.num_tokens;
        let stream = step.stream;
        let moe_out_ptr: DevicePtr = if out_fp32 {
            self.block_out_fp32_rows().into()
        } else {
            self.block_out_fp16_rows().into()
        };
        let t_mhc2 = self.layer_profiler.as_ref().and_then(|p| p.mark(stream));
        if self.joins_next_attention(li, step) {
            let next_layer = &self.layers[li + 1];
            self.run_mhc_transition(
                if summed { None } else { step.comm },
                moe_out_ptr,
                self.row_ptr(&self.d_pre_a, 16, 0),
                next_layer.attn_norm,
                &next_layer.hc_attn,
                self.row_mut(&self.d_pre_b, 16, 0),
                num_tokens,
                out_fp32,
                stream,
            )?;
        } else {
            self.mix_beside.join(stream)?;
            ops_mhc::hc_expand_fp32(
                &OnecatHcCollapseExpandDesc {
                    block_out: moe_out_ptr.as_ptr(),
                    hidden_inout_fp32: self.hidden_rows(),
                    post_fp32: self.post_rows(),
                    comb_fp32: self.comb_rows(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    block_out_fp32: out_fp32,
                    ..Default::default()
                },
                stream,
            )?;
        }
        if let Some(p) = &self.layer_profiler {
            p.record_span(ProfileBucket::Mhc, t_mhc2, stream);
        }
        Ok(())
    }

    /// True when the sum of the experts' output of layer `li` happens inside `close_layer`.
    pub(super) fn close_sums_experts(&self, li: usize, step: &LayerStep<'_>) -> bool {
        self.joins_next_attention(li, step)
            && self.can_fuse_ll_ar_mhc(step.comm, step.dims.num_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::{Halves, first_half_rows, half_ranges, runs_of_half};

    #[test]
    fn halves_cover_every_row_of_every_sequence_once() {
        for (starts, tokens) in [
            (vec![0, 1024], 1024),
            (vec![0, 700, 701, 1000], 1000),
            (vec![0, 512, 1024], 1024),
            (vec![0, 385], 385),
        ] {
            let split = first_half_rows(tokens);
            assert!(split % 64 == 0 && split > 0 && split < tokens);
            let both = half_ranges(&starts, split);
            let (a, b) = both.split_at(starts.len());
            assert_eq!((a[0], b[0]), (0, 0));
            assert_eq!(*a.last().unwrap_or(&0), split);
            assert_eq!(*b.last().unwrap_or(&0), tokens - split);
            for s in 1..starts.len() {
                let rows = (a[s] - a[s - 1]) + (b[s] - b[s - 1]);
                assert_eq!(rows, starts[s] - starts[s - 1]);
                // Where a sequence has rows in the first half, its rows of the second follow on.
                assert!(b[s] == b[s - 1] || a[s] == split);
            }
        }
    }
    #[test]
    fn halves_see_their_share_of_the_image_spans() {
        let runs = [(0, 300, false), (300, 400, true), (700, 324, false)];
        assert_eq!(
            runs_of_half(&runs, 0, 512),
            [(0, 300, false), (300, 212, true)]
        );
        assert_eq!(
            runs_of_half(&runs, 512, 512),
            [(0, 188, true), (188, 324, false)]
        );
        assert!(runs_of_half(&[], 512, 512).is_empty());
    }

    #[test]
    fn part_buffers_hold_every_half() {
        for max_step in [256, 512, 1024, 1536, 2048, 4096] {
            let rows = Halves::part_rows(true, max_step);
            assert_eq!(Halves::part_rows(false, max_step), max_step);
            assert!(rows <= max_step);
            for tokens in super::MIN_ROWS_IN_HALVES..=(max_step as i32) {
                let first = first_half_rows(tokens);
                assert!(first as usize <= rows && (tokens - first) as usize <= rows);
            }
        }
    }
}
