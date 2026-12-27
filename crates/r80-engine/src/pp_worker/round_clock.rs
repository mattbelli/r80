// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — `ONECAT_PP_PROFILE=1`: where the time of a round goes, besides the programs of the stages.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use tracing::info;

/// Rounds between two lines of the log.
pub(super) const EVERY: u64 = 16;

#[inline]
pub(super) fn profiling() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("ONECAT_PP_PROFILE").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// A round as the coordinator sees it, for one round at a time.
#[derive(Default)]
pub(super) struct RoundClock {
    rounds: u64,
    answered: Option<Instant>,
    marks: [Option<Instant>; 3],
}

impl RoundClock {
    /// 0: the round is planned, 1: the other stages have it, 2: stage 0 has queued its part.
    pub(super) fn mark(&mut self, place: usize) {
        if profiling() {
            self.marks[place] = Some(Instant::now());
        }
    }

    pub(super) fn answer(&mut self) {
        if !profiling() {
            return;
        }
        let now = Instant::now();
        self.rounds += 1;
        let before = self.answered.replace(now);
        if let (Some(before), [Some(planned), Some(sent), Some(queued)]) = (before, self.marks)
            && self.rounds.is_multiple_of(EVERY)
        {
            let ms = |d: Duration| format!("{:.2}", d.as_secs_f64() * 1e3);
            info!(
                plan_ms = ms(planned.saturating_duration_since(before)),
                send_ms = ms(sent.saturating_duration_since(planned)),
                queue_ms = ms(queued.saturating_duration_since(sent)),
                answer_ms = ms(now.saturating_duration_since(queued)),
                all_ms = ms(now.duration_since(before)),
                "PP_PROF round"
            );
        }
    }
}
