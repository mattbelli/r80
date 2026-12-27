// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Drafts copied from the text so far.
//
// An answer often repeats what stands further up: a file it edits, a command, a name. What followed
// there is then a better guess than a drafter's, and there are as many words of it as one wants. A
// place in the text counts by how many words before it are the same as the last words here. The first
// drafts of the drafter may be among them: then the copy starts behind those.

/// Places are looked up by so many words before them.
pub(super) const KEY: usize = 4;
/// Equal words beyond this many say nothing new.
const MOST_SAME: usize = 48;
/// So many places with the same key are compared, the latest first.
const TRIES: usize = 16;
/// A text that left its source comes back to it soon: so many words further on, in both of them, two
/// equal words are enough, and they count for six more.
const NEAR: usize = 256;
const NEAR_SAME: usize = 2;
const NEAR_BONUS: usize = 6;

/// A place in the text where a copy would start, and how many words before it are the same as here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Place {
    pub(super) at: usize,
    pub(super) same: usize,
}

/// The text of one sequence, whose places are found by the words before them.
#[derive(Debug, Clone)]
pub(super) struct TextSoFar {
    words: Vec<i32>,
    /// For each hash of a key the latest place behind it, 0 for none.
    latest: Vec<u32>,
    /// For each place, from 1 on, the one before it with the same hash.
    earlier: Vec<u32>,
    /// Where the last copy stopped: there and here.
    stopped: Option<(usize, usize)>,
}

impl TextSoFar {
    pub(super) fn new(words: &[i32]) -> Self {
        let buckets = (2 * words.len())
            .next_power_of_two()
            .clamp(1 << 14, 1 << 20);
        let room = words.len() + words.len() / 8 + 4096;
        let mut text = Self {
            words: Vec::with_capacity(room),
            latest: vec![0; buckets],
            earlier: Vec::with_capacity(room),
            stopped: None,
        };
        words.iter().for_each(|&word| text.push(word));
        text
    }

    pub(super) fn len(&self) -> usize {
        self.words.len()
    }

    pub(super) fn last(&self) -> Option<i32> {
        self.words.last().copied()
    }

    fn bucket(&self, key: &[i32; KEY]) -> usize {
        let mixed = key.iter().fold(0_u64, |mixed, &word| {
            let mixed =
                (mixed ^ u64::from(word.cast_unsigned())).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            mixed ^ (mixed >> 32)
        });
        (mixed >> 12) as usize & (self.latest.len() - 1)
    }

    /// The last words of the text and `tail` behind it, from the end.
    fn back<'a>(&'a self, tail: &'a [i32]) -> impl Iterator<Item = i32> + 'a {
        tail.iter().rev().chain(self.words.iter().rev()).copied()
    }

    /// The key of the place behind the text and `tail`.
    fn key(&self, tail: &[i32]) -> Option<[i32; KEY]> {
        let mut key = [0; KEY];
        let mut words = self.back(tail);
        for word in &mut key {
            *word = words.next()?;
        }
        Some(key)
    }

    fn push(&mut self, word: i32) {
        self.words.push(word);
        let before = self.key(&[]).map_or(0, |key| {
            let bucket = self.bucket(&key);
            std::mem::replace(&mut self.latest[bucket], self.words.len() as u32)
        });
        self.earlier.push(before);
    }

    /// The answer goes on with `words`. The last copy got as far as the place `stopped` in the text,
    /// with so many of these words.
    pub(super) fn goes_on(&mut self, words: &[i32], stopped: Option<(usize, usize)>) {
        if let Some((there, words)) = stopped {
            self.stopped = Some((there, self.words.len() + words));
        }
        words.iter().for_each(|&word| self.push(word));
    }

    /// How many words before `place` are the same as those before the end of `tail`.
    fn same(&self, place: usize, tail: &[i32]) -> usize {
        let there = self.words[..place].iter().rev();
        let pairs = self.back(tail).zip(there).take(MOST_SAME);
        pairs.take_while(|(here, there)| here == *there).count()
    }

    /// The place with the most equal words before it, if the answer went on with `tail`.
    pub(super) fn find(&self, tail: &[i32]) -> Option<Place> {
        let here = self.words.len() + tail.len();
        let key = self.key(tail)?;
        let mut best = Place { at: 0, same: 0 };
        let mut place = self.latest[self.bucket(&key)] as usize;
        for _ in 0..TRIES {
            if place == 0 {
                break;
            }
            if place < here {
                let same = self.same(place, tail);
                if same > best.same {
                    best = Place { at: place, same };
                }
            }
            place = self.earlier[place - 1] as usize;
        }
        if let Some((there, then)) = self.stopped
            && here - then < NEAR
        {
            let mut places = there..(there + NEAR).min(self.words.len());
            let near = places.find_map(|at| {
                let same = self.same(at, tail);
                (same >= NEAR_SAME).then_some(Place {
                    at,
                    same: same + NEAR_BONUS,
                })
            });
            best = near.filter(|n| n.same > best.same).unwrap_or(best);
        }
        (best.same >= KEY).then_some(best)
    }

    /// `tail` and what follows `at`, `count` words in all. A copy that reaches its own start goes on
    /// with itself: that is how a pattern repeats.
    pub(super) fn copy(&self, tail: &[i32], at: usize, count: usize) -> Vec<i32> {
        let mut words = tail.to_vec();
        for from in at.. {
            if words.len() >= count {
                break;
            }
            let word = match from.checked_sub(self.words.len()) {
                None => self.words.get(from),
                Some(own) => words.get(own),
            };
            let Some(&word) = word else { break };
            words.push(word);
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Words that all differ, from `first` on.
    fn fresh(first: i32, count: i32) -> Vec<i32> {
        (first..first + count).collect()
    }

    #[test]
    fn the_longest_match_wins_and_the_latest_of_equal_ones() {
        let mut text = [&[1, 2, 3, 4, 5, 6][..], &fresh(100, 50)].concat();
        text.extend([9, 3, 4, 5, 6, 70]);
        text.extend(fresh(200, 50));
        text.extend([8, 3, 4, 5, 6, 80]);
        text.extend(fresh(300, 50));
        text.extend([1, 2, 3, 4, 5, 6]);
        let text = TextSoFar::new(&text);
        // Six equal words at the very start against four at the two later places.
        assert_eq!(text.find(&[]), Some(Place { at: 6, same: 6 }));
        assert_eq!(text.copy(&[], 6, 3), [100, 101, 102]);
        // With another word in front all places are as good, and the last one counts.
        let mut other = text.clone();
        other.goes_on(&[7, 3, 4, 5, 6], None);
        let place = other.find(&[]).unwrap();
        assert_eq!((place.same, other.copy(&[], place.at, 1)), (4, vec![7]));
        assert!(text.find(&[999]).is_none());
    }

    #[test]
    fn a_copy_may_start_behind_drafts() {
        let mut words = fresh(0, 40);
        words.extend([500, 501, 10, 11]);
        let text = TextSoFar::new(&words);
        assert_eq!(text.find(&[]), None);
        assert_eq!(text.find(&[12]), None);
        let place = text.find(&[12, 13]).unwrap();
        assert_eq!(place, Place { at: 14, same: 4 });
        assert_eq!(text.copy(&[12, 13], place.at, 5), [12, 13, 14, 15, 16]);
    }

    #[test]
    fn a_pattern_goes_on_with_itself() {
        let text = TextSoFar::new(&[&fresh(50, 20)[..], &[1, 2, 3, 1, 2, 3, 1, 2]].concat());
        let place = text.find(&[]).unwrap();
        assert_eq!(place.same, 5);
        assert_eq!(text.copy(&[], place.at, 8), [3, 1, 2, 3, 1, 2, 3, 1]);
        // The same behind drafts that belong to the pattern.
        let place = text.find(&[3, 1, 2]).unwrap();
        assert_eq!(text.copy(&[3, 1, 2], place.at, 6), [3, 1, 2, 3, 1, 2]);
    }

    #[test]
    fn behind_an_edit_two_words_bring_the_copy_back() {
        let source = fresh(0, 60);
        let mut text = TextSoFar::new(&[&source[..], &fresh(500, 9), &source[..10]].concat());
        assert_eq!(text.find(&[]), Some(Place { at: 10, same: 10 }));
        // Ten more words held, then the answer went another way.
        text.goes_on(&source[10..20], Some((20, 10)));
        text.goes_on(&[900, 901], None);
        assert_eq!(text.find(&[]), None);
        text.goes_on(&[23, 24], None);
        assert_eq!(text.find(&[]), Some(Place { at: 25, same: 8 }));
        assert_eq!(text.copy(&[], 25, 3), [25, 26, 27]);
        // Far behind the edit two words say nothing any more.
        text.goes_on(&fresh(2_000, 300), None);
        text.goes_on(&[33, 34], None);
        assert_eq!(text.find(&[]), None);
    }

    #[test]
    fn a_long_text_full_of_the_same_words() {
        let words: Vec<i32> = (0..100_000)
            .map(|i| if i % 7 < 5 { i % 7 } else { i * 31 % 5_003 })
            .collect();
        let started = std::time::Instant::now();
        let text = TextSoFar::new(&words);
        let built = started.elapsed();
        let started = std::time::Instant::now();
        let found = (0..1_000).filter_map(|i| text.find(&[i % 9, 0, 1, 2, 3, 4]));
        assert_eq!(found.count(), 1_000);
        println!(
            "built in {built:?}, 1,000 searches in {:?}",
            started.elapsed()
        );
        assert_eq!(
            (text.len(), text.last()),
            (words.len(), words.last().copied())
        );
    }
}
