// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Pictures in the prompts of GLM-5.4: their rows, and the rotary positions of tokens in and behind them.

//! Every token of a picture first gets the row of one word, then the row the tower made of its part of the picture. A
//! picture may be longer than a prompt chunk, so all its rows wait in pinned CPU RAM for the chunks that follow.
//!
//! The tokens of a picture stand on a grid, and rotary pairs turn by their time, row or column. The text behind it goes
//! on from the largest of these. So from there on, rotary positions are smaller than places in the context.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::mla_sparse as ops_sparse;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatRopeAnglesDesc, OnecatStream, PinnedBuf, Session,
};
use r80_vision::{GLM_MAX_IMAGE_TOKENS, GlmVisionTower};
use r80_weights::vision_tower_file;

use crate::{StepInput, VisionStepInput};

use super::GlmLoopRank;
use super::forward::Step;

/// CPU RAM per rank for the rows of pictures: two of the largest, for two prompts that take turns.
const KEPT_BYTES: usize = 192 << 20;

/// Tells one picture from another: its content and the grid of its tokens.
type Key = (u64, Option<[i32; 3]>);

fn key(picture: &VisionStepInput) -> Key {
    (picture.content_hash, picture.grid_thw)
}

fn tokens(picture: &VisionStepInput) -> usize {
    picture.step_token_positions.len()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Held {
    key: Key,
    at: usize,
    len: usize,
}

/// Which pictures have their rows in the pinned memory, one behind the other in a ring. Cards read and write there in
/// the order of the steps, so a place can be given away while a copy from it is still queued.
struct Ring {
    held: Vec<Held>,
    next: usize,
    size: usize,
}

impl Ring {
    fn find(&self, key: Key) -> Option<usize> {
        self.held.iter().find(|h| h.key == key).map(|h| h.at)
    }

    /// Room for pictures behind the last ones. Those that were there are forgotten.
    fn put(&mut self, pictures: impl Iterator<Item = (Key, usize)> + Clone) -> Result<usize> {
        let len: usize = pictures.clone().map(|(_, len)| len).sum();
        ensure!(
            len <= self.size,
            "{len} bytes of picture rows, there is room for {}",
            self.size
        );
        let at = if self.next + len <= self.size {
            self.next
        } else {
            0
        };
        self.held.retain(|h| h.at + h.len <= at || at + len <= h.at);
        self.next = at;
        for (key, len) in pictures {
            self.held.push(Held {
                key,
                at: self.next,
                len,
            });
            self.next += len;
        }
        Ok(at)
    }
}

/// Rows that stay together: the first one in the picture, its place in the step, and how many.
fn runs(places: &[i32]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (row, &place) in places.iter().enumerate() {
        let Ok(place) = usize::try_from(place) else {
            continue;
        };
        match runs.last_mut() {
            Some((from, to, count)) if (*from + *count, *to + *count) == (row, place) => {
                *count += 1;
            }
            _ => runs.push((row, place, 1)),
        }
    }
    runs
}

/// The tower of this rank and the rows of the last pictures.
pub(super) struct Pictures {
    tower: GlmVisionTower,
    rows: PinnedBuf<u8>,
    ring: Ring,
}

impl Pictures {
    /// The picture part in `pack`, if there is one.
    pub(super) fn open(
        sess: &Session,
        pack: &Path,
        (rank, ranks): (usize, usize),
        hidden: usize,
    ) -> Result<Option<Self>> {
        let file = pack.join(vision_tower_file(rank));
        if !file.is_file() {
            return Ok(None);
        }
        let tower = GlmVisionTower::open(sess, &file, (rank, ranks), hidden)
            .with_context(|| format!("the picture part in {}", file.display()))?;
        Ok(Some(Self {
            tower,
            rows: PinnedBuf::zeroed(KEPT_BYTES)?,
            ring: Ring {
                held: Vec::new(),
                next: 0,
                size: KEPT_BYTES,
            },
        }))
    }

    /// Scratch memory that the tower borrows.
    pub(super) fn memory(&self) -> usize {
        self.tower.most_memory()
    }

    fn row_bytes(&self) -> usize {
        self.tower.out() * 2
    }

    /// Rows for a picture that do not come from the tower.
    #[cfg(test)]
    pub(super) fn keep(&mut self, picture: &VisionStepInput, rows: &[u16]) -> Result<()> {
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let at = self.ring.put([(key(picture), bytes.len())].into_iter())?;
        self.rows[at..at + bytes.len()].copy_from_slice(&bytes);
        Ok(())
    }

    /// The next step reads its pictures itself.
    #[cfg(test)]
    pub(super) fn forget(&mut self) {
        self.ring.held.clear();
    }

    /// Reads the first picture, and with it those behind it that are new and still fit.
    fn read(
        &mut self,
        pictures: &[VisionStepInput],
        scratch: &DeviceBuffer,
        step: &Step<'_>,
    ) -> Result<()> {
        let (mut group, mut room): (Vec<&VisionStepInput>, _) = (Vec::new(), GLM_MAX_IMAGE_TOKENS);
        for p in pictures {
            let known = self.ring.find(key(p)).is_some() || group.iter().any(|g| key(g) == key(p));
            if !known && tokens(p) <= room {
                room -= tokens(p);
                group.push(p);
            }
        }
        let canvases: Vec<_> = group.iter().map(|p| p.image.as_ref()).collect();
        let borrowed = (DeviceMutPtr::from_buf(scratch), scratch.len());
        let (rows, count) =
            self.tower
                .encode(step.sess, step.comm, &canvases, borrowed, step.stream)?;
        ensure!(
            count == GLM_MAX_IMAGE_TOKENS - room,
            "pictures with {} tokens in the prompt have {count} rows",
            GLM_MAX_IMAGE_TOKENS - room
        );
        let row = self.row_bytes();
        let at = self
            .ring
            .put(group.iter().map(|p| (key(p), tokens(p) * row)))?;
        let to = self.rows.as_device_mut_ptr().byte_add(at);
        ops_mem::memcpy_d2h_ptr_async(to, rows, count * row, step.stream)
    }

    /// Puts the rows of `pictures` where the step has their tokens.
    fn place(
        &mut self,
        pictures: &[VisionStepInput],
        residual: &DeviceBuffer,
        scratch: &DeviceBuffer,
        step: &Step<'_>,
    ) -> Result<()> {
        let row = self.row_bytes();
        for (i, picture) in pictures.iter().enumerate() {
            ensure!(
                picture.video_frames.is_empty() && tokens(picture) <= GLM_MAX_IMAGE_TOKENS,
                "GLM-5.4 reads single pictures of up to {GLM_MAX_IMAGE_TOKENS} tokens"
            );
            if self.ring.find(key(picture)).is_none() {
                self.read(&pictures[i..], scratch, step)?;
            }
            let at = self.ring.find(key(picture));
            let at = at.context("the rows of a picture are gone")?;
            for (from, to, count) in runs(&picture.step_token_positions) {
                ensure!(
                    to + count <= step.rows(),
                    "a picture goes beyond the step's {} tokens",
                    step.rows()
                );
                ops_mem::memcpy_h2d_ptr_async(
                    DeviceMutPtr::from_buf_offset(residual, to * row),
                    self.rows.as_device_ptr().byte_add(at + from * row),
                    count * row,
                    step.stream,
                )?;
            }
        }
        Ok(())
    }
}

/// The axis that turns each rotary pair: time, row and column in turns, as long as one has pairs left.
fn pair_axes(sections: [i32; 3]) -> Vec<i32> {
    let mut left = sections.map(|s| s.max(0));
    let pairs: i32 = left.iter().sum();
    (0..pairs)
        .map(|pair| {
            let turn = (0..3).map(|i| (pair as usize + i) % 3);
            let axis = turn.into_iter().find(|&a| left[a] > 0).unwrap_or(0);
            left[axis] -= 1;
            axis as i32
        })
        .collect()
}

/// So many uploads of the shifts may wait for the card, more than steps ever do.
const UPLOADS: usize = 16;

/// By how much the rotary pairs of a token turn.
pub(super) struct Turns {
    pair_axis: DeviceBuffer, // [pairs] INT32
    /// How far the rotary positions of a sequence are from its places in the context, by state slot.
    shifts: DeviceBuffer, // [batch + 1] INT32
    known: Vec<i32>,
    /// The shifts of the last uploads. A step may change them while the card still works on the one before.
    uploads: PinnedBuf<i32>, // [UPLOADS, batch + 1]
    next: usize,
}

impl Turns {
    pub(super) fn new(
        sess: &Session,
        sections: Option<[i32; 3]>,
        pairs: usize,
        slots: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let axes = sections.map_or_else(|| vec![0; pairs], pair_axes);
        ensure!(
            axes.len() == pairs,
            "`mrope_section` has {} rotary pairs, the attention {pairs}",
            axes.len()
        );
        let pair_axis = sess.alloc_buffer(pairs * 4)?;
        pair_axis.copy_from_host_slice(&axes, stream)?;
        let turns = Self {
            pair_axis,
            shifts: sess.alloc_zeroed(slots * 4, stream)?,
            known: vec![0; slots],
            uploads: PinnedBuf::zeroed(UPLOADS * slots)?,
            next: 0,
        };
        ops_mem::stream_sync(stream)?;
        Ok(turns)
    }

    /// Every step says how far its sequences are shifted. This is rarely news.
    pub(super) fn note(&mut self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        let mut news = false;
        for (s, &slot) in input.state_slots.iter().enumerate() {
            let shift = input.rope_pos_deltas.get(s).copied().unwrap_or(0);
            let slot = usize::try_from(slot).ok();
            if let Some(known) = slot.and_then(|slot| self.known.get_mut(slot)) {
                news |= *known != shift;
                *known = shift;
            }
        }
        if !news {
            return Ok(());
        }
        let (slots, at) = (self.known.len(), self.next * self.known.len());
        self.next = (self.next + 1) % UPLOADS;
        self.uploads[at..at + slots].copy_from_slice(&self.known);
        let from = self.uploads.as_device_ptr().byte_add(at * 4);
        ops_mem::memcpy_h2d_ptr_async(
            DeviceMutPtr::from_buf(&self.shifts),
            from,
            slots * 4,
            stream,
        )
    }
}

impl GlmLoopRank {
    /// The rotary angles of all tokens.
    pub(super) fn turn_pairs(&self, step: &Step<'_>) -> Result<()> {
        let (b, io) = (&self.buf, &self.step_io);
        let ints = |buf: &DeviceBuffer| DevicePtr::from_buf(buf).as_typed_ptr::<i32>();
        let mut desc = OnecatRopeAnglesDesc {
            positions: self.positions(0),
            inv_freq_fp32: DevicePtr::from_buf(&b.inv_freq).as_typed_ptr::<f32>(),
            out_cos_sin_fp32: DeviceMutPtr::from_buf(&b.angles).as_typed_mut_ptr::<f32>(),
            num_tokens: step.dims.num_tokens,
            num_axes: 1,
            num_pairs: (self.dims.rope / 2) as i32,
            ..Default::default()
        };
        if io.has_active_mrope {
            desc.positions = io.mrope_positions_ptr().as_typed_ptr::<i32>();
            desc.pair_axis = ints(&self.turns.pair_axis);
            desc.num_axes = 3;
        } else {
            desc.token_to_seq = self.token_to_seq(0);
            desc.state_slots = ints(&io.d_state_slots);
            desc.shift_by_slot = ints(&self.turns.shifts);
        }
        ops_sparse::rope_angles_fp32(&desc, step.stream)
    }

    /// Puts the step's pictures into the residual stream.
    pub(super) fn place_pictures(&mut self, step: &Step<'_>) -> Result<()> {
        let waiting = self.step_io.take_staged_vision_inputs();
        if waiting.is_empty() {
            return Ok(());
        }
        let pictures = self.pictures.as_mut();
        let pictures = pictures.context("the pack has no picture part")?;
        pictures.place(&waiting, &self.buf.residual, self.buf.scratch(), step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_take_turns_like_in_the_official_code() {
        // GlmLoopRotaryEmbedding.compute_mrope_axes([8, 12, 12])
        let mut want: Vec<i32> = (0..24).map(|pair| pair % 3).collect();
        want.extend([1, 1, 2, 1, 1, 2, 2, 2]);
        assert_eq!(pair_axes([8, 12, 12]), want);
        assert_eq!(pair_axes([4, 0, 0]), [0; 4]);
    }

    #[test]
    fn rows_that_stay_together_are_one_copy() {
        assert_eq!(runs(&[-1, -1, 0, 1, 2, -1]), [(2, 0, 3)]);
        assert_eq!(
            runs(&[7, 8, 10, 11, -1, 12]),
            [(0, 7, 2), (2, 10, 2), (5, 12, 1)]
        );
        assert!(runs(&[-1; 4]).is_empty());
    }

    #[test]
    fn new_pictures_take_the_place_of_the_oldest() -> Result<()> {
        let mut ring = Ring {
            held: Vec::new(),
            next: 0,
            size: 100,
        };
        let k = |hash: u64| (hash, None);
        assert_eq!(ring.put([(k(1), 30), (k(2), 20)].into_iter())?, 0);
        assert_eq!(ring.put([(k(3), 40)].into_iter())?, 50);
        let places = |ring: &Ring| [1, 2, 3, 4, 5].map(|h| ring.find(k(h)));
        assert_eq!(places(&ring), [Some(0), Some(30), Some(50), None, None]);
        // Ten bytes are left at the end, so the next one starts over.
        assert_eq!(ring.put([(k(4), 35)].into_iter())?, 0);
        assert_eq!(places(&ring), [None, None, Some(50), Some(0), None]);
        assert_eq!(ring.put([(k(5), 15)].into_iter())?, 35);
        assert_eq!(places(&ring), [None, None, Some(50), Some(0), Some(35)]);
        assert!(ring.put([(k(6), 101)].into_iter()).is_err());
        Ok(())
    }
}
