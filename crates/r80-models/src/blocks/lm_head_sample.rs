// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Words drawn from a sharded LM head without gathering scores.

use anyhow::{Result, bail, ensure};
use r80_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, ONECAT_NUCLEUS_WORDS, OnecatDtype, OnecatStream,
    Session, comm as ops_comm, lm_head as ops_lm_head,
};

use super::gpu_draws::GpuDraws;
use super::lm_head::UnifiedLmHead;
use super::require_comm;

/// 32-bit words per row: noisy score, score and ID of the first words; the mass above each.
const PACKED: usize = 3 * ONECAT_NUCLEUS_WORDS;
const MASSES: usize = ONECAT_NUCLEUS_WORDS + 1;

/// Rows of `rows_per_seq` per sequence of `draws`, one text position per row.
pub struct DrawRows<'a> {
    pub draws: &'a GpuDraws,
    pub positions: DevicePtr,
    pub rows_per_seq: usize,
    pub num_rows: usize,
}

/// What the ranks tell each other for a draw from the nucleus.
pub(super) struct NucleusBuf {
    first: DeviceBuffer,
    gathered: DeviceBuffer,
    words: DeviceBuffer,
    mass: DeviceBuffer,
    gathered_mass: DeviceBuffer,
    max_rows: usize,
}

impl NucleusBuf {
    pub(super) fn new(
        sess: &Session,
        max_rows: usize,
        tp_size: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let buf = |words: usize| sess.alloc_zeroed(max_rows * words * 4, stream);
        Ok(Self {
            first: buf(PACKED)?,
            gathered: buf(PACKED * tp_size)?,
            words: buf(ONECAT_NUCLEUS_WORDS)?,
            mass: buf(MASSES)?,
            gathered_mass: buf(MASSES * tp_size)?,
            max_rows,
        })
    }
}

impl UnifiedLmHead {
    /// Draws one word per row from `softmax(d_logits / temperature)`, over the whole vocabulary
    /// or its nucleus (top-p), and writes the same words on every rank. Rows with temperature 0
    /// are greedy.
    pub fn draw_words(
        &self,
        comm: Option<&Comm>,
        rows: &DrawRows<'_>,
        out_token_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = rows.num_rows;
        if !self.is_active() || !self.vocab_owned() || n * 4 > self.d_local_max_ids.len() {
            bail!("draw_words: {n} rows on a head without its own vocabulary shard");
        }
        let from = ops_lm_head::GumbelRows {
            logits: DevicePtr::from_buf(&self.d_logits),
            temperatures: rows.draws.temperatures(),
            seeds: rows.draws.seeds(),
            positions: rows.positions,
            rows_per_seq: rows.rows_per_seq as i32,
            batch_size: n as i32,
            local_vocab_size: self.vocab_local,
            vocab_offset: self.vocab_offset,
        };
        if let Some(buf) = rows.draws.nucleus() {
            let top_ps = rows.draws.top_ps();
            return self.draw_from_nucleus(comm, &from, buf, top_ps, out_token_ids, stream);
        }
        ops_lm_head::local_gumbel_argmax_fp16(
            &from,
            DeviceMutPtr::from_buf(&self.d_local_max_vals),
            DeviceMutPtr::from_buf(&self.d_local_max_ids),
            stream,
        )?;
        self.mark_local_argmax_ready();
        self.finish_greedy_argmax(comm, n as i32, out_token_ids, false, true, false, stream)
    }

    fn draw_from_nucleus(
        &self,
        comm: Option<&Comm>,
        rows: &ops_lm_head::GumbelRows,
        buf: &NucleusBuf,
        top_ps: DevicePtr,
        out_token_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = rows.batch_size as usize;
        ensure!(n <= buf.max_rows, "{n} rows, at most {}", buf.max_rows);
        let world = self.tp_size.max(1);
        // One rank alone has gathered everything already.
        let gather = |mine: &DeviceBuffer, all: &DeviceBuffer, words: usize, dtype| {
            if world == 1 {
                return Ok(DevicePtr::from_buf(mine));
            }
            ops_comm::all_gather(
                require_comm(comm, "draws from the nucleus")?,
                DevicePtr::from_buf(mine),
                DeviceMutPtr::from_buf(all),
                n * words,
                dtype,
                stream,
            )?;
            anyhow::Ok(DevicePtr::from_buf(all))
        };
        ops_lm_head::local_gumbel_topk_fp16(rows, DeviceMutPtr::from_buf(&buf.first), stream)?;
        let int32 = OnecatDtype::ONECAT_DTYPE_INT32;
        let gathered = gather(&buf.first, &buf.gathered, PACKED, int32)?;
        ops_lm_head::nucleus_mass_fp16(
            rows,
            gathered,
            world as i32,
            DeviceMutPtr::from_buf(&buf.words),
            DeviceMutPtr::from_buf(&buf.mass),
            stream,
        )?;
        let fp32 = OnecatDtype::ONECAT_DTYPE_FP32;
        let picked = ops_lm_head::NucleusRows {
            words: DevicePtr::from_buf(&buf.words),
            mass: gather(&buf.mass, &buf.gathered_mass, MASSES, fp32)?,
            top_ps,
            rows_per_seq: rows.rows_per_seq,
            world_size: world as i32,
            batch_size: rows.batch_size,
        };
        ops_lm_head::nucleus_pick(&picked, out_token_ids, stream)
    }
}
