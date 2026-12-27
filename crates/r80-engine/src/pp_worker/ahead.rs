// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Rounds that are sent ahead of the answer to the one before (`stage_ahead` says why).
//
// What comes behind a round is known well enough if its drafts were copied from the text, for the copy
// goes on, or if they lead to a place that the text has passed before. The words that come next are then
// drafts for a round of their own. A guess costs nothing: if it was wrong, the last stage goes on as if
// there had been none.

use std::sync::Arc;

use anyhow::{Context, Result};
use r80_models::blocks::Drafts;

use super::coordinator::{InFlightMb, InFlightSeq, PpCoordinator};
use super::copies::TextSoFar;
use super::draft_cut::{Checking, Choice, Company, Ground, Line};
use super::draft_plan::RoundSeq;
use super::stage_vocab_draw::gpus_draw;
use super::wire::{Ahead, PpStepWire, PpWireFrame, STEP_MODE_VERIFY6_DSPARK};

/// A round that counts on all drafts of the one before it.
pub(super) struct NextRound<'a> {
    seq: RoundSeq<'a>,
    /// Its words, the anchor included.
    rows: usize,
    checking: Checking,
}

/// A round that was sent ahead. The answer to the one before it tells whether it runs.
#[derive(Debug, Clone)]
pub(super) struct RoundAhead {
    round: InFlightMb,
    checking: Checking,
}

/// What probably comes behind the first `drafts` drafts of the round that `checking` describes: a word
/// and up to `most` drafts behind it. Nothing comes behind a word of `ends`.
fn behind(
    text: &TextSoFar,
    checking: &Checking,
    drafts: usize,
    most: usize,
    ends: &[i32],
) -> Option<(i32, Line)> {
    let last = checking.grounds.get(drafts.checked_sub(1)?)?;
    let drafts = checking.words.get(..drafts)?;
    if drafts.iter().any(|word| ends.contains(word)) {
        return None;
    }
    let (at, same) = match (checking.copy, last) {
        (Some((behind, from)), Ground::Copied(same)) => (from + drafts.len() - behind, same + 1),
        _ => text.find(drafts).map(|place| (place.at, place.same))?,
    };
    let mut words = text
        .copy(drafts, at, drafts.len() + 1 + most)
        .split_off(drafts.len());
    let end = words.iter().position(|word| ends.contains(word));
    words.truncate(end.map_or(words.len(), |end| end + 1));
    if words.len() < 2 {
        return None;
    }
    let more = words.split_off(1);
    let line = Line {
        grounds: (1..=more.len())
            .map(|more| Ground::Copied(same + more))
            .collect(),
        words: more,
        copy: Some((0, at + 1)),
    };
    Some((words[0], line))
}

impl PpCoordinator {
    /// The round that can be sent ahead behind the one of `rows` words that `sequences` have next or under
    /// way, if that is one sequence and enough is known about it.
    pub(super) fn plan_ahead<'a>(
        &self,
        step: &PpStepWire,
        sequences: &[RoundSeq<'a>],
        rows: usize,
    ) -> Option<NextRound<'a>> {
        let &[(place, slot, position, word, blocks)] = sequences else {
            return None;
        };
        if !self.works_ahead || !(step.is_pure_greedy() || gpus_draw(step)) {
            return None;
        }
        let state = self.spec_slots.get(usize::try_from(slot).ok()?)?;
        let here = usize::try_from(position).ok()? + 1;
        let text = state.text.as_ref()?;
        if text.len() != here || text.last() != Some(word) {
            return None;
        }
        let shapes = self.captured_verify_shapes.iter();
        let most = shapes.map(|&(_, rows)| rows).max()?;
        let (word, line) = behind(text, &state.checking, rows - 1, most, &self.end_tokens)?;
        let position = position + rows as i32;
        let seq = (place, slot, position, word, blocks);
        let room = state.can_prelaunch_blocks(
            position as usize,
            self.draft_width,
            self.block_size,
            self.staging_per_slot,
            blocks,
        );
        let usual = self.draft_width + 1;
        let widths = self.widths(&[seq], usual);
        if !room || !widths.contains(&usual) || position + usual as i32 > self.graph_max_kv_len {
            return None;
        }
        let choice = Choice::of(step, place);
        let kind = (1, Company::Ahead);
        let lines = [(choice, vec![line])];
        let rows = self.draft_cut.choose(kind, &lines, &widths);
        let [(choice, mut lines)] = lines;
        let line = lines.pop()?;
        Some(NextRound {
            seq,
            rows: rows.map_or(usual, |(rows, _)| rows),
            checking: Checking {
                choice,
                grounds: line.grounds,
                copy: line.copy,
                words: line.words,
            },
        })
    }

    /// Sends `next` right behind the round it counts on, whose answer is still to come.
    pub(super) fn send_ahead(
        &mut self,
        step: &PpStepWire,
        next: NextRound<'_>,
        micro_batch_id: u32,
    ) -> Result<()> {
        let NextRound {
            seq,
            rows,
            checking,
        } = next;
        let (_, slot, position, word, _) = seq;
        let state = usize::try_from(slot)
            .ok()
            .and_then(|slot| self.spec_slots.get_mut(slot));
        state.context("a round ahead for no slot")?.pending_drafts =
            Some((position, word, checking.words.clone().into()));
        let step = self.build_verify_from_specs(step, &[seq], rows, Vec::new(), true)?;
        let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) = self.take_maintenance();
        let frame = Arc::new(PpWireFrame {
            step,
            mode: STEP_MODE_VERIFY6_DSPARK,
            ahead: Ahead {
                counts_on_last: true,
                next_may_count: checking.words.len() >= rows,
            },
            micro_batch_id,
            commit_slots,
            commit_accept_idx,
            kv_copy_src,
            kv_copy_dst,
            prefix_deltas: self.take_prefix_deltas(),
        });
        self.send_and_run_stage0(frame)?;
        self.sent_ahead += 1;
        self.ahead = Some(RoundAhead {
            round: InFlightMb {
                micro_batch_id,
                verify_k: rows,
                seqs: vec![InFlightSeq {
                    slot,
                    pos: position,
                    tok: word,
                }],
                company: Company::Ahead,
            },
            checking,
        });
        Ok(())
    }

    /// Takes note of the answer to a round, with its drafts for the next one. Without any, the round that
    /// was sent ahead behind it runs, and the last position it writes is returned.
    pub(super) fn ahead_answered(&mut self, drafts: &Drafts) -> Option<usize> {
        let next = self.ahead.take().filter(|_| drafts.words.is_empty())?;
        let seq = next.round.seqs.first()?;
        let last = seq.pos as usize + next.round.verify_k - 1;
        self.spec_slots.get_mut(seq.slot as usize)?.checking = next.checking;
        self.in_flight.push_back(next.round);
        self.ran_ahead += 1;
        Some(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENDS: [i32; 1] = [999];

    fn checks(words: &[i32], copy: Option<(usize, usize)>, same: usize) -> Checking {
        let copied = copy.map_or(words.len(), |(behind, _)| behind);
        let ground = |at: usize| match at.checked_sub(copied) {
            None => Ground::Drafter(0.9),
            Some(more) => Ground::Copied(same + more),
        };
        Checking {
            grounds: (0..words.len()).map(ground).collect(),
            words: words.to_vec(),
            copy,
            ..Checking::default()
        }
    }

    #[test]
    fn a_copy_goes_on_behind_its_round() {
        let source: Vec<i32> = (0..100).collect();
        let text = TextSoFar::new(&[&source[..], &[500, 10, 11, 12, 13]].concat());
        // Two words of the drafter, then a copy from place 16 on. The round checks 7 of them.
        let line: Vec<i32> = (14..40).collect();
        let round = checks(&line, Some((2, 16)), 6);
        let (word, next) = behind(&text, &round, 7, 5, &ENDS).unwrap();
        assert_eq!((word, &next.words[..]), (21, &[22, 23, 24, 25, 26][..]));
        assert_eq!(next.copy, Some((0, 22)));
        // The last draft had 6 + 4 equal words before it, the word behind it 11 and the next one 12.
        assert_eq!(next.grounds[0], Ground::Copied(12));
        assert_eq!(next.grounds.len(), 5);
        // And the one behind that goes on in the same way.
        let round = Checking {
            words: next.words,
            grounds: next.grounds,
            copy: next.copy,
            ..Checking::default()
        };
        let (word, next) = behind(&text, &round, 3, 2, &ENDS).unwrap();
        assert_eq!((word, next.words), (25, vec![26, 27]));
    }

    #[test]
    fn the_text_knows_what_follows_the_drafts() {
        let source: Vec<i32> = (0..100).collect();
        let text = TextSoFar::new(&[&source[..], &[500, 600, 700]].concat());
        let round = checks(&[800, 30, 31, 32, 33], None, 0);
        let (word, next) = behind(&text, &round, 5, 3, &ENDS).unwrap();
        assert_eq!((word, next.words), (34, vec![35, 36, 37]));
        assert_eq!(next.grounds[0], Ground::Copied(5));
        // Not behind three equal words, nor where the round has fewer drafts than places.
        assert!(behind(&text, &round, 4, 3, &ENDS).is_none());
        assert!(behind(&text, &round, 6, 3, &ENDS).is_none());
        assert!(behind(&text, &round, 0, 3, &ENDS).is_none());
    }

    #[test]
    fn nothing_comes_behind_the_end_of_an_answer() {
        let source: Vec<i32> = (0..100).collect();
        let text = TextSoFar::new(&[&source[..], &[500, 10, 11, 12, 13]].concat());
        let line: Vec<i32> = (14..40).collect();
        let round = checks(&line, Some((0, 14)), 4);
        let words = |ends: &[i32]| behind(&text, &round, 7, 5, ends).map(|(_, line)| line.words);
        assert_eq!(words(&[24]), Some(vec![22, 23, 24]));
        // The next word itself, or one of the drafts it stands behind.
        assert_eq!(words(&[21]), None);
        assert_eq!(words(&[17]), None);
    }
}
