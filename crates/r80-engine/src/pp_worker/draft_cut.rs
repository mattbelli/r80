// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Which drafts a round checks, and how many.
//
// Every word that a round checks takes time, and a draft behind a wrong one is worth nothing. The
// drafter says how sure it was of each word, and for a copied one the equal words before it speak;
// earlier rounds tell how often such words held, and what one more word costs. A draft is checked if
// the words it brings on average outweigh those that the same time would bring in an average round.

use std::collections::HashMap;
use std::time::Instant;

/// Certainty is counted in bins with these bounds, finest where the drafter is nearly sure.
const BOUNDS: [f32; 11] = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995];
const BINS: usize = BOUNDS.len() + 1;
/// So many places behind the anchor have their own counts. Later ones share the last.
const PLACES: usize = 7;
/// What everything counted so far is worth after one more round.
const KEPT: f64 = 0.998;
/// The drafter's own word weighs as much as this many checked drafts, and the count over all places
/// as much as this many at one place.
const TRUST_IN_DRAFTER: f64 = 10.0;
const TRUST_IN_ALL_PLACES: f64 = 30.0;
/// Copied words are counted by the equal words before them, in bins from these numbers on.
const SAME: [usize; COPY_BINS] = [4, 6, 8, 12, 20, 40];
const COPY_BINS: usize = 6;
/// How often they held in a long session of a coding agent, which weighs as much as this many.
const COPIES_HELD: [f64; COPY_BINS] = [0.66, 0.74, 0.83, 0.89, 0.92, 0.98];
const TRUST_IN_COPIES: f64 = 20.0;
/// One more word per sequence is taken to cost this share of a round until rounds of different
/// widths have been timed. The guess weighs as much as this many of them.
const GUESSED_SHARE: f64 = 0.055;
const TRUST_IN_GUESS: f64 = 8.0;
/// Rounds that are timed at full width before the first cut.
const FIRST_ROUNDS: f64 = 8.0;
/// A round this many times slower than usual was held up by something else.
const HELD_UP: f64 = 3.0;

#[derive(Debug, Clone, Copy, Default)]
struct Count {
    held: f64,
    seen: f64,
}

impl Count {
    /// The share of drafts that held, if `guess` counts for `trust` of them.
    fn share(&self, guess: f64, trust: f64) -> f64 {
        (self.held + trust * guess) / (self.seen + trust)
    }
}

/// What speaks for a draft.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Ground {
    /// The drafter was so sure of it.
    Drafter(f32),
    /// It is copied from a place with so many equal words before it.
    Copied(usize),
}

/// How often drafts held whose predecessors had held.
#[derive(Debug, Clone, Copy, Default)]
struct Record {
    anywhere: [Count; BINS],
    at: [[Count; BINS]; PLACES],
    copied: [Count; COPY_BINS],
}

impl Record {
    fn bin(certainty: f32) -> usize {
        BOUNDS.iter().filter(|&&bound| certainty >= bound).count()
    }

    fn copy_bin(same: usize) -> usize {
        let above = SAME.iter().filter(|&&least| same >= least).count();
        above.saturating_sub(1)
    }

    fn chance(&self, place: usize, ground: Ground) -> f64 {
        match ground {
            Ground::Drafter(certainty) => {
                let bin = Self::bin(certainty);
                let said = f64::from(certainty).clamp(0.0, 1.0);
                let anywhere = self.anywhere[bin].share(said, TRUST_IN_DRAFTER);
                self.at[place.min(PLACES - 1)][bin].share(anywhere, TRUST_IN_ALL_PLACES)
            }
            Ground::Copied(same) => {
                let bin = Self::copy_bin(same);
                self.copied[bin].share(COPIES_HELD[bin], TRUST_IN_COPIES)
            }
        }
    }

    /// The first `held` of `checked` drafts were right, the next one was wrong. Nothing is known
    /// about those behind it.
    fn learn(&mut self, grounds: &[Ground], checked: usize, held: usize) {
        let counts = self.anywhere.iter_mut().chain(&mut self.copied);
        for count in counts.chain(self.at.iter_mut().flatten()) {
            count.held *= KEPT;
            count.seen *= KEPT;
        }
        for (place, &ground) in grounds.iter().take(checked.min(held + 1)).enumerate() {
            let note = |count: &mut Count| {
                count.held += f64::from(u8::from(place < held));
                count.seen += 1.0;
            };
            match ground {
                Ground::Drafter(certainty) => {
                    let bin = Self::bin(certainty);
                    note(&mut self.anywhere[bin]);
                    note(&mut self.at[place.min(PLACES - 1)][bin]);
                }
                Ground::Copied(same) => note(&mut self.copied[Self::copy_bin(same)]),
            }
        }
    }
}

/// Times of rounds as a straight line over the words they checked per sequence.
#[derive(Debug, Clone, Copy, Default)]
struct RoundTimes {
    rounds: f64,
    rows: f64,
    ms: f64,
    rows_rows: f64,
    rows_ms: f64,
    words: f64,
}

impl RoundTimes {
    fn learn(&mut self, rows: usize, words: usize, ms: f64) {
        if self.rounds >= FIRST_ROUNDS && ms * self.rounds > HELD_UP * self.ms {
            return;
        }
        let rows = rows as f64;
        for (sum, new) in [
            (&mut self.rounds, 1.0),
            (&mut self.rows, rows),
            (&mut self.ms, ms),
            (&mut self.rows_rows, rows * rows),
            (&mut self.rows_ms, rows * ms),
            (&mut self.words, words as f64),
        ] {
            *sum = *sum * KEPT + new;
        }
    }

    /// What one more row per sequence takes.
    fn row_ms(&self) -> f64 {
        let (rows, ms) = (self.rows / self.rounds, self.ms / self.rounds);
        let spread = (self.rows_rows - self.rows * rows).max(0.0);
        let together = self.rows_ms - self.rows * ms;
        let guess = GUESSED_SHARE * ms;
        let row_ms = (together + TRUST_IN_GUESS * guess) / (spread + TRUST_IN_GUESS);
        row_ms.max(0.0)
    }

    /// The words that the time of one more row per sequence brings in an average round.
    fn price(&self) -> Option<f64> {
        let known = self.rounds >= FIRST_ROUNDS && self.ms > 0.0;
        known.then(|| self.row_ms() * self.words / self.ms)
    }
}

/// How a sequence chooses its words, which decides what the drafter's certainty means.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Choice {
    #[default]
    Best,
    /// Drafter and model draw with the same noise.
    DrawnAlike,
    /// Only the model draws.
    Drawn,
}

/// Drafts for one sequence, and what speaks for each of them.
#[derive(Debug, Clone, Default)]
pub(super) struct Line {
    pub(super) words: Vec<i32>,
    pub(super) grounds: Vec<Ground>,
    /// The copied ones start behind so many drafts, and come from that place in the text.
    pub(super) copy: Option<(usize, usize)>,
}

/// What a round checks of one sequence.
#[derive(Debug, Clone, Default)]
pub(super) struct Checking {
    pub(super) choice: Choice,
    pub(super) grounds: Vec<Ground>,
    pub(super) copy: Option<(usize, usize)>,
    /// The drafts themselves, some more than the round has room for.
    pub(super) words: Vec<i32>,
}

/// What the stages do while they work on a round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(super) enum Company {
    /// Nothing else.
    #[default]
    Alone,
    /// Other rounds run beside it.
    Others,
    /// It was sent ahead: the first stages did their part while the last one checked the round before.
    Ahead,
}

/// Rounds that take the same time if they check the same number of words: how many sequences, and
/// what else runs.
pub(super) type RoundKind = (usize, Company);

#[derive(Debug, Default)]
pub(super) struct DraftCut {
    records: [Record; 3],
    times: HashMap<RoundKind, RoundTimes>,
    last: Option<(RoundKind, Instant)>,
}

impl DraftCut {
    /// Something else than rounds ran: the time until the next one says nothing.
    pub(super) fn interrupted(&mut self) {
        self.last = None;
    }

    /// A round of `kind` is done at `now`. It checked `rows` words of each sequence, the anchor
    /// included, and `done` gives what was checked and how many words came out.
    pub(super) fn learn(
        &mut self,
        kind: RoundKind,
        rows: usize,
        done: &[(&Checking, usize)],
        now: Instant,
    ) {
        for (checking, words) in done {
            let record = &mut self.records[checking.choice as usize];
            let (checked, held) = (rows.saturating_sub(1), words.saturating_sub(1));
            record.learn(&checking.grounds, checked, held);
        }
        if let Some((_, before)) = self.last.filter(|(last, _)| *last == kind) {
            let ms = now.saturating_duration_since(before).as_secs_f64() * 1e3;
            let words = done.iter().map(|(_, words)| words).sum();
            self.times.entry(kind).or_default().learn(rows, words, ms);
        }
        self.last = Some((kind, now));
    }

    /// How long rounds took, for the log.
    pub(super) fn times(&self) -> String {
        let known = self.times.iter().filter(|(_, t)| t.rounds >= FIRST_ROUNDS);
        let mut lines: Vec<String> = known
            .map(|((sequences, company), t)| {
                let others = match company {
                    Company::Alone => "",
                    Company::Others => " beside others",
                    Company::Ahead => " sent ahead",
                };
                let (row_ms, rows) = (t.row_ms(), t.rows / t.rounds);
                let ms = t.ms / t.rounds + row_ms * (8.0 - rows);
                format!("{sequences} x 8 rows{others} {ms:.1} ms, {row_ms:.2} ms per row")
            })
            .collect();
        lines.sort();
        lines.join("; ")
    }

    /// The words that the time of one more row brings elsewhere. Behind a round that was sent ahead come
    /// usual ones again, so theirs count.
    fn price(&self, kind: RoundKind) -> Option<f64> {
        if kind.1 != Company::Ahead {
            return self.times.get(&kind)?.price();
        }
        let usual = self.times.get(&(kind.0, Company::Alone))?;
        let price = usual.price()?;
        let own = self.times.get(&kind).filter(|t| t.rounds >= FIRST_ROUNDS);
        Some(own.map_or(price, |t| t.row_ms() * usual.words / usual.ms))
    }

    /// How many drafts hold on average if the first ones of `line` are checked: none, one, and so on
    /// up to `most`.
    fn held(&self, choice: Choice, line: &Line, most: usize) -> Vec<f64> {
        let record = &self.records[choice as usize];
        let (mut alive, mut held) = (1.0, vec![0.0]);
        for place in 0..most {
            let ground = line.grounds.get(place);
            alive *= ground.map_or(0.0, |&ground| record.chance(place, ground));
            held.push(held[place] + alive);
        }
        held
    }

    /// The one of `widths`, in rows per sequence, that brings the most words for its time, and which
    /// of its lines each sequence has checked. The first line is the drafter's. None if too little
    /// is known.
    pub(super) fn choose(
        &self,
        kind: RoundKind,
        sequences: &[(Choice, Vec<Line>)],
        widths: &[usize],
    ) -> Option<(usize, Vec<usize>)> {
        let price = self.price(kind)?;
        let most = widths.iter().copied().max()?.saturating_sub(1);
        let mut held = Vec::with_capacity(sequences.len());
        for (choice, lines) in sequences {
            if lines.first()?.grounds.is_empty() {
                return None;
            }
            let lines = lines.iter().map(|line| self.held(*choice, line, most));
            held.push(lines.collect::<Vec<_>>());
        }
        let best = |lines: &Vec<Vec<f64>>, drafts: usize| -> (usize, f64) {
            let worth = lines.iter().map(|held| held[drafts]).enumerate();
            // The first of equal ones.
            worth.fold((0, f64::MIN), |a, b| if b.1 > a.1 { b } else { a })
        };
        let worth = |rows: usize| {
            let held: f64 = held.iter().map(|lines| best(lines, rows - 1).1).sum();
            held - price * (rows - 1) as f64
        };
        let rows = widths.iter().copied().filter(|&rows| rows > 1);
        let rows = rows.max_by(|&a, &b| worth(a).total_cmp(&worth(b)).then(b.cmp(&a)))?;
        let lines = held.iter().map(|lines| best(lines, rows - 1).0).collect();
        Some((rows, lines))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    const ALONE: RoundKind = (1, Company::Alone);
    const PAIR: RoundKind = (2, Company::Alone);
    const ALL: [usize; 7] = [2, 3, 4, 5, 6, 7, 8];

    fn grounds(certainty: &[f32]) -> Vec<Ground> {
        certainty.iter().map(|&c| Ground::Drafter(c)).collect()
    }

    /// What a round that checks these drafts learns from.
    fn checks(line: &Line) -> Checking {
        Checking {
            grounds: line.grounds.clone(),
            ..Checking::default()
        }
    }

    fn sure(certainty: &[f32]) -> Line {
        Line {
            words: vec![1; certainty.len()],
            grounds: grounds(certainty),
            copy: None,
        }
    }

    /// The rows for one sequence with nothing but these drafts.
    fn rows_for(cut: &DraftCut, line: &Line, widths: &[usize]) -> Option<usize> {
        let one = [(Choice::Best, vec![line.clone()])];
        cut.choose(ALONE, &one, widths).map(|(rows, _)| rows)
    }

    /// Rounds of 38.6 ms and 3.15 ms per draft, as estimated for GLM-5.4.
    fn round_ms(rows: usize) -> f64 {
        38.6 + 3.15 * (rows - 1) as f64
    }

    struct Clock(Instant);

    impl Clock {
        fn after(&mut self, ms: f64) -> Instant {
            self.0 += Duration::from_secs_f64(ms / 1e3);
            self.0
        }
    }

    #[test]
    fn chances_start_with_the_drafters_word_and_follow_what_happened() {
        let mut record = Record::default();
        let chance = |record: &Record, place, sure| record.chance(place, Ground::Drafter(sure));
        assert!((chance(&record, 0, 0.85) - 0.85).abs() < 1e-6);
        // Of the drafts it calls 0.85 sure, every other one holds at the first place.
        for round in 0..400 {
            record.learn(&grounds(&[0.85, 0.85]), 1, round % 2);
        }
        assert!((chance(&record, 0, 0.85) - 0.5).abs() < 0.03);
        // A place without counts of its own takes over the common ones.
        assert!((chance(&record, 3, 0.85) - 0.5).abs() < 0.03);
        assert!((chance(&record, 0, 0.65) - 0.65).abs() < 1e-6);
        // The second place turns out to be worse.
        for _ in 0..200 {
            record.learn(&grounds(&[0.85, 0.85]), 2, 1);
        }
        assert!(chance(&record, 1, 0.85) < 0.2 && chance(&record, 0, 0.85) > 0.6);
    }

    #[test]
    fn copies_are_trusted_by_the_words_before_them() {
        let mut record = Record::default();
        let chance = |record: &Record, same| record.chance(0, Ground::Copied(same));
        assert!(chance(&record, 4) < 0.7 && chance(&record, 400) > 0.97);
        assert_eq!(chance(&record, 12), chance(&record, 19));
        // Short matches mislead this time; long ones have counts of their own.
        for _ in 0..100 {
            record.learn(&[Ground::Copied(5), Ground::Copied(6)], 2, 0);
        }
        assert!(chance(&record, 4) < 0.2 && (chance(&record, 6) - 0.74).abs() < 1e-6);
        // What was never checked counts for nothing.
        record.learn(&[Ground::Copied(50); 31], 15, 15);
        assert!((record.copied[COPY_BINS - 1].seen - 15.0).abs() < 1e-9);
    }

    #[test]
    fn the_price_of_a_row_comes_from_the_clock() {
        let mut times = RoundTimes::default();
        for _ in 0..7 {
            times.learn(8, 4, round_ms(8));
        }
        assert_eq!(times.price(), None);
        for round in 0..300 {
            let rows = if round % 3 == 0 { 3 } else { 8 };
            times.learn(rows, 3, round_ms(rows));
        }
        let per_ms = times.words / times.ms;
        let row_ms = times.price().unwrap() / per_ms;
        assert!((row_ms - 3.15).abs() < 0.02, "{row_ms}");
        // A round that something held up for a second changes nothing.
        let before = times.price();
        times.learn(8, 3, 1_000.0);
        assert_eq!(times.price(), before);
    }

    #[test]
    fn unsure_drafts_are_cut_and_sure_ones_all_checked() {
        let (mut cut, mut clock) = (DraftCut::default(), Clock(Instant::now()));
        let (likely, wide) = (sure(&[0.99; 7]), [2, 3, 4, 5, 6, 7, 8, 16, 32]);
        let mixed = sure(&[0.99, 0.97, 0.1, 0.99, 0.99, 0.99, 0.99]);
        assert_eq!(rows_for(&cut, &likely, &ALL), None);
        for _ in 0..20 {
            cut.learn(ALONE, 8, &[(&checks(&likely), 4)], clock.after(round_ms(8)));
        }
        assert_eq!(rows_for(&cut, &sure(&[0.999; 7]), &wide), Some(8));
        assert_eq!(rows_for(&cut, &mixed, &wide), Some(3));
        assert_eq!(rows_for(&cut, &sure(&[0.05; 7]), &wide), Some(2));
        // Two rows are the least, and widths without a graph are left out.
        assert_eq!(rows_for(&cut, &mixed, &[4, 8]), Some(4));
        // Nothing is known about two sequences at once, or about drafts without certainty.
        let two = vec![(Choice::Best, vec![mixed.clone()]); 2];
        assert_eq!(cut.choose(PAIR, &two, &ALL), None);
        assert_eq!(rows_for(&cut, &sure(&[]), &ALL), None);
    }

    #[test]
    fn a_long_copy_is_checked_in_one_wide_round() {
        let (mut cut, mut clock) = (DraftCut::default(), Clock(Instant::now()));
        let drafts = sure(&[0.8; 7]);
        let ms = |rows: usize| 41.5 + 0.94 * rows as f64;
        for round in 0..40 {
            let rows = [8, 4][round % 2];
            cut.learn(ALONE, rows, &[(&checks(&drafts), 4)], clock.after(ms(rows)));
        }
        // Forty rounds outweigh the guess for the price of a row, but do not silence it.
        assert_eq!(cut.times(), "1 x 8 rows 49.2 ms, 1.02 ms per row");
        let copy = |same: usize, count: usize| Line {
            words: vec![7; count],
            grounds: (same..same + count).map(Ground::Copied).collect(),
            copy: Some((0, 99)),
        };
        let wide = [2, 3, 4, 5, 6, 7, 8, 16, 32];
        let choose = |lines: Vec<Line>, widths: &[usize]| {
            cut.choose(ALONE, &[(Choice::Best, lines)], widths).unwrap()
        };
        assert_eq!(
            choose(vec![drafts.clone(), copy(40, 31)], &wide),
            (32, vec![1])
        );
        assert_eq!(
            choose(vec![drafts.clone(), copy(40, 31)], &ALL),
            (8, vec![1])
        );
        // A copy that ends soon, and one that hardly anything speaks for.
        let (rows, line) = choose(vec![drafts.clone(), copy(40, 9)], &wide);
        assert_eq!((rows, line), (16, vec![1]));
        assert_eq!(choose(vec![drafts.clone(), copy(4, 3)], &wide).1, [0]);
        // Two sequences share the width; each takes the better of its lines for it.
        for _ in 0..40 {
            let done = [(&checks(&drafts), 4), (&checks(&drafts), 4)];
            cut.learn(PAIR, 8, &done, clock.after(ms(16)));
        }
        let lines = vec![drafts.clone(), copy(40, 31)];
        let two = [(Choice::Best, vec![drafts]), (Choice::Drawn, lines)];
        let (rows, line) = cut.choose(PAIR, &two, &[4, 8, 16]).unwrap();
        assert_eq!((rows, line), (16, vec![0, 1]));
    }

    #[test]
    fn a_round_sent_ahead_costs_only_the_last_stage_time() {
        const AHEAD: RoundKind = (1, Company::Ahead);
        let (mut cut, mut clock) = (DraftCut::default(), Clock(Instant::now()));
        let copy = Line {
            words: vec![7; 31],
            grounds: vec![Ground::Copied(8); 31],
            copy: Some((0, 99)),
        };
        let checked = checks(&copy);
        let rows = |cut: &DraftCut, kind| {
            let one = [(Choice::Best, vec![copy.clone()])];
            cut.choose(kind, &one, &[8, 16, 32]).map(|(rows, _)| rows)
        };
        assert_eq!(rows(&cut, AHEAD), None);
        for round in 0..40 {
            let rows = [8, 16][round % 2];
            let took = 30.0 + 1.3 * rows as f64;
            cut.learn(ALONE, rows, &[(&checked, 5)], clock.after(took));
        }
        // Until such rounds have been timed, a row is taken to cost what it usually does.
        assert_eq!((rows(&cut, ALONE), rows(&cut, AHEAD)), (Some(8), Some(8)));
        for round in 0..40 {
            let rows = [8, 16][round % 2];
            let took = 22.0 + 0.3 * rows as f64;
            cut.learn(AHEAD, rows, &[(&checked, 5)], clock.after(took));
        }
        assert_eq!((rows(&cut, ALONE), rows(&cut, AHEAD)), (Some(8), Some(16)));
    }

    #[test]
    fn only_rounds_that_follow_each_other_are_timed() {
        let mut cut = DraftCut::default();
        let mut clock = Clock(Instant::now());
        let draft = checks(&sure(&[0.9; 7]));
        let timed = |cut: &DraftCut| cut.times.get(&ALONE).map_or(0.0, |t| t.rounds);
        cut.learn(ALONE, 8, &[(&draft, 4)], clock.after(50.0));
        assert_eq!(timed(&cut), 0.0);
        cut.learn(ALONE, 8, &[(&draft, 4)], clock.after(50.0));
        assert_eq!(timed(&cut), 1.0);
        cut.interrupted();
        cut.learn(ALONE, 8, &[(&draft, 4)], clock.after(900.0));
        cut.learn(PAIR, 8, &[(&draft, 4); 2], clock.after(70.0));
        cut.learn(ALONE, 8, &[(&draft, 4)], clock.after(50.0));
        assert_eq!(timed(&cut), 1.0);
    }

    /// Runs rounds on text whose drafts hold with chances the drafter overstates, and returns the
    /// words per second.
    fn writes(rounds: usize, mut rows: impl FnMut(&mut DraftCut, &Line) -> usize) -> f64 {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let (mut cut, mut clock) = (DraftCut::default(), Clock(Instant::now()));
        let (mut words, mut ms) = (0, 0.0);
        for _ in 0..rounds {
            // Half of the words are easy; the certainty of the others is anywhere.
            let said: Vec<f32> = (0..7)
                .map(|_| if random() < 0.5 { 0.997 } else { random() })
                .collect();
            let line = sure(&said);
            let checked = rows(&mut cut, &line);
            let holds = said[..checked - 1]
                .iter()
                .take_while(|&&c| random() < c.powf(1.5))
                .count();
            let took = round_ms(checked) + f64::from(random());
            words += holds + 1;
            ms += took;
            let done = [(&checks(&line), holds + 1)];
            cut.learn(ALONE, checked, &done, clock.after(took));
        }
        1e3 * words as f64 / ms
    }

    #[test]
    fn choosing_every_round_beats_the_best_fixed_width() {
        let chosen = writes(4_000, |cut, draft| rows_for(cut, draft, &ALL).unwrap_or(8));
        let fixed: Vec<f64> = ALL.iter().map(|&k| writes(4_000, |_, _| k)).collect();
        let best = fixed.iter().copied().fold(0.0, f64::max);
        assert!(
            chosen > 1.05 * best,
            "{chosen:.1} words per second, fixed widths {fixed:.1?}"
        );
    }
}
