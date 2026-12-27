// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Steps that are sent ahead, as the cards of a stage see them.
//
// While the last stage checks the drafts of a step, the stages before it have nothing to do. If it is
// likely what comes behind those drafts, they can work on that already: such a step is sent ahead, right
// behind the one it counts on. The last stage runs it only if all drafts held and the word behind them is
// the one it starts with, and then the step before needs no new drafts. Otherwise it is passed over and
// gets no answer. What the other stages wrote into the context for it is overwritten, like the rows of
// any other drafts that did not hold.

use std::sync::{Arc, mpsc};

use anyhow::{Context, Result};
use r80_models::blocks::Drafts;
use r80_models::blocks::meeting::Seat;

use super::host_tier::HostMoves;
use super::kept_point::KeptPoint;
use super::wire::{PpStepWire, PpWireFrame, StageStepReply};

pub(super) enum StageRankCmd {
    Step {
        step_seq: u64,
        async_recv_gen: Option<u64>,
        frame: Arc<PpWireFrame>,
    },
    /// Copies between this card and CPU RAM, to be done before the next step. Not answered: a
    /// failure is the answer to that step.
    Move(Arc<HostMoves>),
    /// Copies on this card that keep a restart point, behind the last step. Not answered either.
    Keep(Arc<KeptPoint>),
    Shutdown,
}

/// The commands for one card in their order. The first card can look at the next one.
pub(super) struct Commands {
    from: mpsc::Receiver<StageRankCmd>,
    next: Option<StageRankCmd>,
    seat: Arc<Seat>,
    /// What the next step counts on came true.
    came_true: bool,
}

impl Commands {
    pub(super) fn new(from: mpsc::Receiver<StageRankCmd>, seat: Arc<Seat>) -> Self {
        Self {
            from,
            next: None,
            seat,
            came_true: false,
        }
    }

    /// Waits for the next command. None if there will not be any more.
    pub(super) fn wait(&mut self) -> Option<StageRankCmd> {
        self.next.take().or_else(|| self.from.recv().ok())
    }

    /// Whether the last stage runs `step`, the one at hand.
    pub(super) fn runs(&mut self, step: &PpWireFrame) -> bool {
        let came_true = std::mem::take(&mut self.came_true);
        came_true || !step.ahead.counts_on_last
    }

    /// All cards come here behind a verify step of one sequence, the first one with the words that came
    /// out. True if the next step counts on them, is here already, and is right.
    pub(super) fn next_runs(
        &mut self,
        step: &PpStepWire,
        words: &Result<Vec<i32>>,
    ) -> Result<bool> {
        let words = words.as_ref().ok();
        let right = words.map(|words| self.next_is_right(step, words));
        let first = self.seat.meet(right)?.first().copied().flatten();
        self.came_true = first.context("the first card did not get the words of a step")?;
        Ok(self.came_true)
    }

    fn next_is_right(&mut self, step: &PpStepWire, words: &[i32]) -> bool {
        let Some((word, held)) = words.split_last() else {
            return false;
        };
        if step.input.token_ids.get(1..words.len()) != Some(held) {
            return false;
        }
        if self.next.is_none() {
            self.next = self.from.try_recv().ok();
        }
        let Some(StageRankCmd::Step { frame, .. }) = &self.next else {
            return false;
        };
        let next = &frame.step.input;
        let behind = step.input.positions[0] + words.len() as i32;
        frame.ahead.counts_on_last
            && next.state_slots == step.input.state_slots
            && next.positions.first() == Some(&behind)
            && next.token_ids.first() == Some(word)
    }
}

/// The first card's answer to a step of one sequence whose drafts all held, with `words` that came out.
/// It has no drafts for the next round, because that one runs already.
pub(super) fn all_held(rank: usize, words: Vec<i32>) -> StageStepReply {
    if rank != 0 {
        return StageStepReply::Empty;
    }
    StageStepReply::Verify6Dspark {
        accepted_counts: vec![words.len() as i32],
        accepted_tokens: words,
        new_drafts: Drafts::default(),
        logprobs: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pp_worker::stage_step_pack::tests::dummy_step_for_pack;
    use crate::pp_worker::wire::{Ahead, STEP_MODE_VERIFY6_DSPARK};

    /// A round of one sequence that checks the words behind the first one.
    fn round(position: i32, words: &[i32], counts_on_last: bool) -> Arc<PpWireFrame> {
        let mut step = dummy_step_for_pack(1);
        step.input.token_ids = words.to_vec();
        step.input.positions = (position..).take(words.len()).collect();
        Arc::new(PpWireFrame {
            step,
            mode: STEP_MODE_VERIFY6_DSPARK,
            ahead: Ahead {
                counts_on_last,
                next_may_count: true,
            },
            micro_batch_id: 0,
            commit_slots: Vec::new(),
            commit_accept_idx: Vec::new(),
            kv_copy_src: Vec::new(),
            kv_copy_dst: Vec::new(),
            prefix_deltas: Vec::new(),
        })
    }

    fn step(frame: &Arc<PpWireFrame>) -> StageRankCmd {
        StageRankCmd::Step {
            step_seq: 0,
            async_recv_gen: None,
            frame: Arc::clone(frame),
        }
    }

    /// Two cards, as they see `next` behind the round `now` once `words` came out: what the first card
    /// and what the second one decide, and whether both run the next step.
    fn decide(
        now: &Arc<PpWireFrame>,
        words: Result<Vec<i32>>,
        next: Vec<StageRankCmd>,
        late: Vec<StageRankCmd>,
    ) -> [Result<(bool, bool)>; 2] {
        let mut seats = Seat::of_stage(2).into_iter().map(Arc::new);
        let (to_first, first) = mpsc::channel();
        let (to_second, second) = mpsc::channel();
        let mut first = Commands::new(first, seats.next().unwrap());
        let mut second = Commands::new(second, seats.next().unwrap());
        for command in next {
            to_first.send(command).unwrap();
        }
        // The second card gets its commands later.
        let now_there = Arc::clone(now);
        let there = std::thread::spawn(move || {
            let settled = second.next_runs(&now_there.step, &Ok(Vec::new()))?;
            for command in late {
                to_second.send(command).unwrap();
            }
            let Some(StageRankCmd::Step { frame, .. }) = second.wait() else {
                return Ok((settled, false));
            };
            Ok((settled, second.runs(&frame)))
        });
        let here = first.next_runs(&now.step, &words).map(|settled| {
            let next = match first.next.take() {
                Some(StageRankCmd::Step { frame, .. }) => first.runs(&frame),
                _ => false,
            };
            (settled, next)
        });
        [here, there.join().unwrap()]
    }

    #[test]
    fn all_cards_run_a_step_that_was_right_and_pass_over_any_other() {
        let now = round(100, &[1, 2, 3, 4], false);
        let ahead = round(104, &[5, 6, 7], true);
        let both = |frame| (vec![step(frame)], vec![step(frame)]);
        let seen = |words: &[i32], (here, there)| {
            decide(&now, Ok(words.to_vec()), here, there).map(Result::unwrap)
        };
        assert_eq!(seen(&[2, 3, 4, 5], both(&ahead)), [(true, true); 2]);
        // A draft did not hold, or the model goes on with another word.
        assert_eq!(seen(&[2, 9, 4, 5], both(&ahead)), [(false, false); 2]);
        assert_eq!(seen(&[2, 3, 4, 9], both(&ahead)), [(false, false); 2]);
        // It belongs to another place.
        let elsewhere = round(103, &[5, 6, 7], true);
        assert_eq!(seen(&[2, 3, 4, 5], both(&elsewhere)), [(false, false); 2]);
        // A step that counts on nothing runs in any case.
        let usual = round(104, &[5, 6, 7], false);
        assert_eq!(seen(&[2, 3, 4, 5], both(&usual)), [(false, true); 2]);
        // It is not here yet when the first card looks: too late for it.
        let late = (Vec::new(), vec![step(&ahead)]);
        assert_eq!(seen(&[2, 3, 4, 5], late), [(false, false), (false, false)]);
    }

    #[test]
    fn a_failure_of_the_first_card_is_one_of_all() {
        let now = round(100, &[1, 2], false);
        let failed = Err(anyhow::anyhow!("no words"));
        let [here, there] = decide(&now, failed, Vec::new(), Vec::new());
        assert!(here.is_err() && there.is_err());
    }

    #[test]
    fn commands_come_in_their_order() {
        let seat = Arc::new(Seat::of_stage(1).remove(0));
        let (to, from) = mpsc::channel();
        let mut commands = Commands::new(from, seat);
        let now = round(0, &[1, 2], false);
        to.send(StageRankCmd::Shutdown).unwrap();
        to.send(step(&now)).unwrap();
        // Something else than a step comes next. It is looked at, not lost.
        assert!(!commands.next_runs(&now.step, &Ok(vec![2, 3])).unwrap());
        assert!(matches!(commands.wait(), Some(StageRankCmd::Shutdown)));
        assert!(matches!(commands.wait(), Some(StageRankCmd::Step { .. })));
        drop(to);
        assert!(commands.wait().is_none());
    }
}
