// SPDX-License-Identifier: Apache-2.0
//! The mixing numbers of the residual streams, computed beside the next sublayer.
//!
//! Every transition also prepares the numbers of the transition after it: 20 rounds of row and column
//! sums that nothing in between reads. For a small decode step they run on a second stream while
//! attention or the experts already go on, and the next reader waits for them. Same numbers as in one go.
//!
//! The second stream is the exchange stream of prompt steps in halves, which small steps leave idle. One
//! stream more than that made reading a long prompt 7 % slower, although no prompt step used it.

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use r80_ops::mem as ops_mem;
use r80_ops::mhc as ops_mhc;
use r80_ops::{Event, OnecatHcTransitionDesc, OnecatStream, Session};

use crate::blocks::is_unsupported;

/// Behind more rows the mixes take card time from the next sublayer instead of idle time: with 8 users
/// writing JSON, 48 rows or so, a round took 2 % longer.
const MAX_ROWS: i32 = 32;

pub(super) struct MixBeside {
    /// Most rows of a step that runs its mixes beside, 0 for none (`ONECAT_DSV41_MIX_BESIDE`).
    max_rows: i32,
    streams_ready: Event,
    mixes_ready: Event,
    /// Mixes are under way that the main stream has not waited for yet.
    under_way: AtomicBool,
}

impl MixBeside {
    pub(super) fn new(sess: &Session, stream: OnecatStream) -> Result<Self> {
        // A step of 0 rows does nothing where the two calls exist; sm_70 has only the one-go transition.
        let none = OnecatHcTransitionDesc::default();
        let max_rows = match ops_mhc::hc_transition_streams_fp32(&none, stream) {
            Ok(()) => std::env::var("ONECAT_DSV41_MIX_BESIDE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(MAX_ROWS)
                .clamp(0, ops_mhc::HC_BESIDE_MAX_TOKENS),
            Err(e) if is_unsupported(&e) => 0,
            Err(e) => return Err(e),
        };
        Ok(Self {
            max_rows,
            streams_ready: Event::new(sess, false)?,
            mixes_ready: Event::new(sess, false)?,
            under_way: AtomicBool::new(false),
        })
    }

    pub(super) fn takes(&self, desc: &OnecatHcTransitionDesc) -> bool {
        desc.hidden_size == 5120 && (1..=self.max_rows).contains(&desc.num_tokens)
    }

    /// Lets `stream` wait for the mixes under way. Has to stand before everything that reads or writes
    /// `d_pre_a`, `d_pre_b`, `d_post_fp32`, `d_comb_fp32` or `d_hc_mixes_ws`, and at the end of every
    /// forward, because a captured graph cannot end with work that nothing waits for.
    pub(super) fn join(&self, stream: OnecatStream) -> Result<()> {
        if self.under_way.swap(false, Ordering::Relaxed) {
            ops_mem::stream_wait_event(stream, &self.mixes_ready)?;
        }
        Ok(())
    }

    /// The transition of `desc` on `stream`, with its mixes left under way on `beside`.
    pub(super) fn run(
        &self,
        desc: &OnecatHcTransitionDesc,
        beside: OnecatStream,
        stream: OnecatStream,
    ) -> Result<()> {
        self.join(stream)?;
        ops_mhc::hc_transition_streams_fp32(desc, stream)?;
        ops_mem::event_record(&self.streams_ready, stream)?;
        ops_mem::stream_wait_event(beside, &self.streams_ready)?;
        ops_mhc::hc_transition_mixes_fp32(desc, beside)?;
        ops_mem::event_record(&self.mixes_ready, beside)?;
        self.under_way.store(true, Ordering::Relaxed);
        Ok(())
    }
}
