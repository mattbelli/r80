// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4: work on a second stream beside the main one.
//
// Prompt chunks in halves sum on it. Short steps put small programs there that the next ones do not wait for: a
// round has 18 programs per pass, and most of them are too small to fill a card.

use anyhow::Result;
use r80_ops::mem as ops_mem;
use r80_ops::{Event, OnecatStream, Session, Stream};

use super::forward::Step;

/// The programs of longer steps fill a card by themselves.
pub(super) const SHORT_ROWS: usize = 64;

/// The second stream, and what it and the main one tell each other. Two pieces of work can be on their way at a time,
/// each in a place of its own.
pub(super) struct SideStream {
    stream: Stream,
    begun: [Event; 2],
    ended: [Event; 2],
    /// Short steps use it, too.
    short_steps: bool,
}

impl SideStream {
    pub(super) fn new(sess: &Session, short_steps: bool) -> Result<Self> {
        let event = || Event::new(sess, false);
        Ok(Self {
            stream: Stream::new(sess, true)?,
            begun: [event()?, event()?],
            ended: [event()?, event()?],
            short_steps,
        })
    }

    /// Whether small programs of this step run here.
    pub(super) fn helps(&self, step: &Step<'_>) -> bool {
        self.short_steps && step.rows() <= SHORT_ROWS
    }

    /// Queues `work` here, behind what the main stream has queued so far.
    pub(super) fn run<'a>(
        &self,
        place: usize,
        step: &Step<'a>,
        work: impl FnOnce(&Step<'a>) -> Result<()>,
    ) -> Result<()> {
        let stream = self.stream.raw();
        ops_mem::event_record(&self.begun[place], step.stream)?;
        ops_mem::stream_wait_event(stream, &self.begun[place])?;
        work(&Step { stream, ..*step })?;
        ops_mem::event_record(&self.ended[place], stream)
    }

    /// What `stream` gets from now on runs after the last work of a place.
    pub(super) fn join(&self, place: usize, stream: OnecatStream) -> Result<()> {
        ops_mem::stream_wait_event(stream, &self.ended[place])
    }

    /// The end of the last work of a place, for programs that wait for it themselves.
    pub(super) fn ended(&self, place: usize) -> &Event {
        &self.ended[place]
    }
}
