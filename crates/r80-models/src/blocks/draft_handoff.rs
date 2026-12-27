// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Drafted words on their way from rank 0 to the CPU, while the card already works on the next step.

use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::{DeviceBuffer, Event, OnecatStream, PinnedBuf, Session};

/// So many rounds may be under way at a time.
const SLOTS: usize = 2;

/// Drafted words, the same number for each sequence, and how sure the drafter was of each of them:
/// between 0 and 1, or nothing at all if it does not say.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Drafts {
    pub words: Vec<i32>,
    pub certainty: Vec<f32>,
}

impl Drafts {
    /// The part of sequence `s` if these are drafts for `sequences`.
    pub fn of(&self, sequences: usize, s: usize) -> Option<Self> {
        let width = self.words.len() / sequences.max(1);
        if width == 0 || self.words.len() != sequences * width {
            return None;
        }
        let here = s * width..(s + 1) * width;
        Some(Self {
            words: self.words.get(here.clone())?.to_vec(),
            certainty: self.certainty.get(here).unwrap_or_default().to_vec(),
        })
    }

    /// Adds drafts for more sequences.
    pub fn append(&mut self, mut more: Self) {
        self.words.append(&mut more.words);
        self.certainty.append(&mut more.certainty);
    }
}

impl From<Vec<i32>> for Drafts {
    fn from(words: Vec<i32>) -> Self {
        Self {
            words,
            certainty: Vec::new(),
        }
    }
}

struct Slot {
    arrived: Event,
    drafts: PinnedBuf<i32>,
    certainty: PinnedBuf<f32>,
    verified: PinnedBuf<i32>,
}

/// Words that the copy stream still moves to the CPU. A reply thread waits for them while rank 0
/// submits the next step.
pub struct DraftTicket {
    slot: usize,
    sequences: usize,
    /// Words drafted per sequence, of the `width` that `finish` returns.
    steps: usize,
    width: usize,
    verified: usize,
    has_certainty: bool,
    slots: Arc<[Mutex<Slot>; SLOTS]>,
}

impl DraftTicket {
    /// Waits for the copy. Returns the verified words and `width` drafts per sequence, zeros
    /// behind the drafted ones.
    pub fn finish_with_vtoks(self) -> Result<(Vec<i32>, Drafts)> {
        if self.sequences == 0 || self.steps == 0 {
            return Ok((Vec::new(), Drafts::default()));
        }
        let slot = self.slots[self.slot]
            .lock()
            .map_err(|_| anyhow::anyhow!("a draft copy panicked"))?;
        slot.arrived.sync()?;
        let verified = slot.verified[..self.verified].to_vec();
        let count = self.sequences * self.steps;
        let mut drafts = Drafts::from(widen(&slot.drafts[..count], self.steps, self.width));
        if self.has_certainty {
            drafts.certainty = widen(&slot.certainty[..count], self.steps, self.width);
        }
        Ok((verified, drafts))
    }

    /// Waits for the copy. Returns `width` drafts per sequence.
    pub fn finish(self) -> Result<Drafts> {
        Ok(self.finish_with_vtoks()?.1)
    }
}

/// Rows of `steps` values as rows of `width`.
fn widen<T: Copy + Default>(rows: &[T], steps: usize, width: usize) -> Vec<T> {
    if steps == width {
        return rows.to_vec();
    }
    let mut out = vec![T::default(); rows.len() / steps * width];
    for (to, from) in out.chunks_mut(width).zip(rows.chunks(steps)) {
        to[..steps].copy_from_slice(from);
    }
    out
}

/// What a draft pass left on the card.
#[derive(Clone, Copy)]
pub struct DraftedWords<'a> {
    pub words: &'a DeviceBuffer,
    pub certainty: Option<&'a DeviceBuffer>,
}

/// Words that a verify step decided and that the CPU gets together with the drafts.
#[derive(Clone, Copy)]
pub struct VerifiedWords<'a> {
    pub words: &'a DeviceBuffer,
    pub count: usize,
}

/// Rank 0's end: where the copies land, and what later steps have to wait for before they
/// overwrite a buffer that is still being read.
pub struct DraftHandoff {
    width: usize,
    slots: Arc<[Mutex<Slot>; SLOTS]>,
    verify_done: [Event; SLOTS],
    drafted: [Event; SLOTS],
    verified_read: Event,
    drafts_read: Event,
    next: usize,
    verified_under_way: bool,
    drafts_under_way: bool,
}

impl DraftHandoff {
    /// `width` drafts for each of `max_sequences`, and `verified` words for all of them.
    pub fn new(
        sess: &Session,
        width: usize,
        verified: usize,
        max_sequences: usize,
    ) -> Result<Self> {
        let event = || Event::new(sess, false);
        let slot = || -> Result<Mutex<Slot>> {
            Ok(Mutex::new(Slot {
                arrived: event()?,
                drafts: PinnedBuf::filled(max_sequences * width, 0)?,
                certainty: PinnedBuf::filled(max_sequences * width, 0.0)?,
                verified: PinnedBuf::filled(verified, 0)?,
            }))
        };
        Ok(Self {
            width,
            slots: Arc::new([slot()?, slot()?]),
            verify_done: [event()?, event()?],
            drafted: [event()?, event()?],
            verified_read: event()?,
            drafts_read: event()?,
            next: 0,
            verified_under_way: false,
            drafts_under_way: false,
        })
    }

    /// The verified words of the step at hand are ready behind what `stream` holds so far.
    pub fn record_verify_done(&self, stream: OnecatStream) -> Result<()> {
        Ok(self.verify_done[self.next].record(stream)?)
    }

    /// `stream` may overwrite the verified words once the last copy has read them.
    pub fn wait_verified_read(&self, stream: OnecatStream) -> Result<()> {
        if self.verified_under_way {
            ops_mem::stream_wait_event(stream, &self.verified_read)?;
        }
        Ok(())
    }

    /// `stream` may overwrite the drafts once the last copy has read them.
    pub fn wait_drafts_read(&self, stream: OnecatStream) -> Result<()> {
        if self.drafts_under_way {
            ops_mem::stream_wait_event(stream, &self.drafts_read)?;
        }
        Ok(())
    }

    /// Copies `steps` drafts per sequence, just launched on `stream`, to the CPU.
    pub fn enqueue(
        &mut self,
        sess: &Session,
        drafts: &DraftedWords<'_>,
        (sequences, steps): (usize, usize),
        verified: Option<VerifiedWords<'_>>,
        stream: OnecatStream,
    ) -> Result<DraftTicket> {
        ensure!(
            (1..=self.width).contains(&steps),
            "{steps} drafts for a hand-off of {}",
            self.width
        );
        let copy = sess.copy_stream();
        let at = self.next;
        self.next = (at + 1) % SLOTS;
        self.drafted[at].record(stream)?;
        let count = verified.map_or(0, |v| v.count);
        {
            let mut slot = self.slots[at]
                .lock()
                .map_err(|_| anyhow::anyhow!("a draft copy panicked"))?;
            ensure!(
                count <= slot.verified.len() && sequences * steps <= slot.drafts.len(),
                "{sequences} sequences and {count} words do not fit the draft hand-off"
            );
            if let Some(v) = verified.filter(|_| count > 0) {
                ops_mem::stream_wait_event(copy, &self.verify_done[at])?;
                v.words
                    .copy_to_host_slice(&mut slot.verified[..count], copy)?;
                self.verified_read.record(copy)?;
                self.verified_under_way = true;
            }
            ops_mem::stream_wait_event(copy, &self.drafted[at])?;
            let all = ..sequences * steps;
            drafts
                .words
                .copy_to_host_slice(&mut slot.drafts[all], copy)?;
            if let Some(certainty) = drafts.certainty {
                certainty.copy_to_host_slice(&mut slot.certainty[all], copy)?;
            }
            slot.arrived.record(copy)?;
            self.drafts_read.record(copy)?;
        }
        self.drafts_under_way = true;
        Ok(DraftTicket {
            slot: at,
            sequences,
            steps,
            width: self.width,
            verified: count,
            has_certainty: drafts.certainty.is_some(),
            slots: Arc::clone(&self.slots),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Drafts, widen};

    #[test]
    fn every_sequence_gets_its_own_drafts() {
        let mut all = Drafts::from(vec![1, 2, 3, 4]);
        assert_eq!(all.of(2, 1), Some(Drafts::from(vec![3, 4])));
        assert_eq!((all.of(3, 0), all.of(2, 2)), (None, None));
        assert_eq!(Drafts::default().of(1, 0), None);
        all.certainty = vec![0.5, 0.6, 0.7, 0.8];
        all.append(Drafts {
            words: vec![5, 6],
            certainty: vec![0.9, 1.0],
        });
        let last = all.of(3, 2).unwrap();
        assert_eq!((last.words, last.certainty), (vec![5, 6], vec![0.9, 1.0]));
    }

    #[test]
    fn short_drafts_get_zeros_behind_them() {
        assert_eq!(widen(&[1, 2, 3, 4], 2, 2), [1, 2, 3, 4]);
        assert_eq!(widen(&[1, 2, 3, 4], 2, 3), [1, 2, 0, 3, 4, 0]);
        assert_eq!(widen(&[7], 1, 5), [7, 0, 0, 0, 0]);
    }
}
