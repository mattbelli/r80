// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Plans a round: which drafts it checks of each sequence, the drafter's own or copies
// from the sequence's text, and how many. Takes note of what came out.

use std::time::Instant;

use super::adaptive_verify::SpecSlotState;
use super::coordinator::PpCoordinator;
use super::copies::TextSoFar;
use super::draft_cut::{Checking, Choice, Company, Ground, Line};
use super::stage_vocab_draw::gpus_draw;
use super::wire::PpStepWire;

/// A sequence of a round: its place in the step, state slot, position and word of the anchor, and its
/// blocks of context.
pub(super) type RoundSeq<'a> = (usize, i32, i32, i32, &'a [i32]);

impl Choice {
    pub(super) fn of(step: &PpStepWire, sequence: usize) -> Self {
        if step.temperatures.get(sequence).is_none_or(|&t| t <= 0.0) {
            Self::Best
        } else if gpus_draw(step) {
            Self::DrawnAlike
        } else {
            Self::Drawn
        }
    }
}

/// The drafter's line, and copies of up to `most` words that start at once or behind some of its
/// drafts. Nothing is copied beyond a word of `ends`.
fn lines(text: &TextSoFar, drafts: Line, most: usize, ends: &[i32]) -> Vec<Line> {
    let mut lines = vec![drafts];
    for behind in 0..=lines[0].words.len() {
        let tail = &lines[0].words[..behind];
        if tail.last().is_some_and(|word| ends.contains(word)) {
            break;
        }
        let Some(place) = text.find(tail) else {
            continue;
        };
        let mut words = text.copy(tail, place.at, most);
        let end = words.iter().position(|word| ends.contains(word));
        words.truncate(end.map_or(words.len(), |end| end + 1));
        let copied = (0..words.len() - behind).map(|more| Ground::Copied(place.same + more));
        let own = lines[0].grounds.iter().copied().take(behind);
        lines.push(Line {
            grounds: own.chain(copied).collect(),
            words,
            copy: Some((behind, place.at)),
        });
    }
    lines
}

impl SpecSlotState {
    /// The answer goes on with `words` behind the anchor at `position`. All but the last one are
    /// drafts of the round under way that held.
    pub(super) fn text_goes_on(&mut self, position: i32, words: &[i32]) {
        let copy = self.checking.copy.take();
        let here = usize::try_from(position).map_or(0, |p| p + 1);
        self.text = self.text.take().filter(|text| text.len() == here);
        if let Some(text) = &mut self.text {
            let held = words.len().saturating_sub(1);
            let copied = copy.filter(|&(behind, _)| held >= behind);
            text.goes_on(
                words,
                copied.map(|(behind, from)| (from + held - behind, held)),
            );
        }
    }
}

impl PpCoordinator {
    /// Drafts could be copied from the text of the sequence in `slot`, if it were known here.
    pub(crate) fn wants_text(&self, slot: i32) -> bool {
        let slot = usize::try_from(slot).ok();
        let state = slot.and_then(|slot| self.spec_slots.get(slot));
        self.copies && state.is_some_and(|state| state.text.is_none())
    }

    /// All words of the sequence in `slot`, up to the anchor of its next round.
    pub(crate) fn give_text(&mut self, slot: i32, words: &[i32]) {
        let slot = usize::try_from(slot).ok();
        if let Some(state) = slot.and_then(|slot| self.spec_slots.get_mut(slot)) {
            state.text = Some(TextSoFar::new(words));
        }
    }

    /// A step outside the rounds brought `word` for the sequence at `place`.
    pub(super) fn one_word_came(&mut self, step: &PpStepWire, place: usize, word: i32) {
        let at = |values: &[i32]| values.get(place).copied().unwrap_or(-1);
        let (slot, position) = (at(&step.input.state_slots), at(&step.input.positions));
        let slot = usize::try_from(slot).ok();
        if let Some(state) = slot.and_then(|slot| self.spec_slots.get_mut(slot)) {
            state.checking.copy = None;
            state.text_goes_on(position, &[word]);
        }
    }

    /// Rows per sequence, the anchor included, that there is a graph for: up to `widest`, and beyond
    /// the drafter's own drafts what fits behind every sequence.
    pub(super) fn widths(&self, sequences: &[RoundSeq<'_>], widest: usize) -> Vec<usize> {
        let shapes = &self.captured_verify_shapes;
        let batches = shapes.iter().map(|&(batch, _)| batch);
        let batch = batches.filter(|&batch| batch >= sequences.len()).min();
        let fits = |rows: usize| {
            sequences.iter().all(|&(_, slot, position, _, blocks)| {
                let state = &self.spec_slots[slot as usize];
                let more = rows - 1;
                position + (more as i32) < self.graph_max_kv_len
                    && state.can_prelaunch_blocks(
                        position as usize,
                        more,
                        self.block_size,
                        self.staging_per_slot,
                        blocks,
                    )
            })
        };
        let rows = shapes.iter().filter(|shape| Some(shape.0) == batch);
        rows.map(|&(_, rows)| rows)
            .filter(|&rows| rows <= widest || (rows > self.draft_width + 1 && fits(rows)))
            .collect()
    }

    /// Decides what the next round checks and leaves the words with the sequences. Returns the rows
    /// per sequence, the anchor included.
    pub(super) fn plan_round(
        &mut self,
        step: &PpStepWire,
        sequences: &[RoundSeq<'_>],
        widest: usize,
        company: Company,
    ) -> usize {
        let widths = if self.spec_dynamic {
            self.widths(sequences, widest)
        } else {
            Vec::new()
        };
        // Without a graph for all drafts of the drafter, nothing is known about other widths either.
        let measured = widths.contains(&widest);
        let most = widths.iter().copied().max().unwrap_or(widest) - 1;
        let choices: Vec<(Choice, Vec<Line>)> = sequences
            .iter()
            .map(|&(place, slot, position, word, _)| {
                let state = &self.spec_slots[slot as usize];
                let drafts = state.pending_drafts.as_ref();
                let own = drafts.map_or_else(Line::default, |(_, _, drafts)| Line {
                    words: drafts.words.clone(),
                    grounds: drafts
                        .certainty
                        .iter()
                        .copied()
                        .map(Ground::Drafter)
                        .collect(),
                    copy: None,
                });
                let here = usize::try_from(position).map_or(0, |p| p + 1);
                let text = state
                    .text
                    .as_ref()
                    .filter(|text| measured && text.len() == here && text.last() == Some(word));
                let lines = match text {
                    Some(text) => lines(text, own, most, &self.end_tokens),
                    None => vec![own],
                };
                (Choice::of(step, place), lines)
            })
            .collect();
        let kind = (sequences.len(), company);
        let chosen = if measured {
            self.draft_cut.choose(kind, &choices, &widths)
        } else {
            None
        };
        let (rows, picked) = chosen.unwrap_or_else(|| (widest, vec![0; sequences.len()]));
        let lines = choices.into_iter().zip(picked);
        for (&(_, slot, ..), ((choice, mut lines), line)) in sequences.iter().zip(lines) {
            let state = &mut self.spec_slots[slot as usize];
            let line = lines.swap_remove(line);
            state.checking = Checking {
                choice,
                grounds: line.grounds,
                copy: line.copy,
                words: line.words.clone(),
            };
            if let Some((_, _, drafts)) = &mut state.pending_drafts {
                drafts.words = line.words;
            }
        }
        rows
    }

    /// Takes note of a round that checked `rows` words of each of `sequences`, given as state slot and
    /// position of the anchor. `words` are those that came out, `counts` of them per sequence.
    pub(super) fn learn_from_round(
        &mut self,
        sequences: &[(i32, i32)],
        counts: &[i32],
        words: &[i32],
        rows: usize,
        company: Company,
    ) {
        let kind = (counts.len(), company);
        let counts = counts
            .iter()
            .map(|&count| (count.max(1) as usize).min(rows));
        let known = |slot: i32| {
            usize::try_from(slot)
                .ok()
                .filter(|&s| s < self.spec_slots.len())
        };
        let done: Vec<(&Checking, usize)> = sequences
            .iter()
            .zip(counts.clone())
            .filter_map(|(&(slot, _), count)| {
                Some((&self.spec_slots[known(slot)?].checking, count))
            })
            .collect();
        self.draft_cut.learn(kind, rows, &done, Instant::now());
        self.dspark_checked_rows += (rows * sequences.len()) as u64;
        let mut from = 0;
        for (&(slot, position), count) in sequences.iter().zip(counts) {
            let came = words.get(from..from + count).unwrap_or_default();
            from += count;
            let state = usize::try_from(slot)
                .ok()
                .and_then(|slot| self.spec_slots.get_mut(slot));
            if let Some(state) = state {
                let copied = state
                    .checking
                    .copy
                    .map_or(0, |(behind, _)| came.len().saturating_sub(1 + behind));
                self.dspark_copied_tokens += copied as u64;
                state.text_goes_on(position, came);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drafter(words: &[i32]) -> Line {
        Line {
            words: words.to_vec(),
            grounds: vec![Ground::Drafter(0.5); words.len()],
            copy: None,
        }
    }

    #[test]
    fn copies_start_at_once_and_behind_drafts() {
        let mut words: Vec<i32> = (0..100).collect();
        words.extend([500, 501, 10, 11]);
        let text = TextSoFar::new(&words);
        // The drafter leaves the known text behind its third word.
        let all = lines(&text, drafter(&[12, 13, 14, 700, 701]), 31, &[999]);
        let starts: Vec<_> = all.iter().map(|line| line.copy).collect();
        assert_eq!(starts, [None, Some((2, 14)), Some((3, 15))]);
        let line = &all[1];
        assert_eq!(line.words, (12..43).collect::<Vec<_>>());
        assert_eq!(line.grounds[..2], [Ground::Drafter(0.5); 2]);
        assert_eq!(line.grounds[2..4], [Ground::Copied(4), Ground::Copied(5)]);
        assert_eq!(line.grounds.len(), 31);
        // Nothing is copied beyond the end of an answer, or behind a draft that ends one.
        let all = lines(&text, drafter(&[12, 13, 14]), 31, &[20]);
        assert_eq!(all[1].words, (12..=20).collect::<Vec<_>>());
        assert_eq!(all[1].grounds.len(), 9);
        assert_eq!(lines(&text, drafter(&[12, 13, 14]), 31, &[12]).len(), 1);
    }

    #[test]
    fn the_text_goes_on_with_what_a_round_brings() {
        let source: Vec<i32> = (0..50).collect();
        let mut state = SpecSlotState {
            text: Some(TextSoFar::new(&[&source[..], &[600, 0, 1, 2, 3]].concat())),
            ..SpecSlotState::default()
        };
        // Four copied words from place 4 behind one draft held, then the answer said something else.
        state.checking.copy = Some((1, 5));
        state.text_goes_on(54, &[4, 5, 6, 7, 8, 900]);
        let text = state.text.as_ref().unwrap();
        assert_eq!((text.len(), text.last()), (61, Some(900)));
        assert!(state.checking.copy.is_none());
        // Two words that follow the place where the copy stopped are enough to find it again.
        state.text_goes_on(60, &[10]);
        state.text_goes_on(61, &[11]);
        let place = state.text.as_ref().unwrap().find(&[]).unwrap();
        assert_eq!(place.at, 12);
        // A text that missed something is given up, and one that nobody gave stays unknown.
        state.text_goes_on(70, &[1]);
        assert!(state.text.is_none());
        state.text_goes_on(71, &[1]);
        assert!(state.text.is_none());
    }
}
