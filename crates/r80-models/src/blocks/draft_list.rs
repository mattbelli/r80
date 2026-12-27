// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Short word list for draft steps.
//
// A draft step ranks some ten thousand likely words instead of the whole vocabulary: the words a
// model writes most (`draft_words.bin` in the pack folder) and the words of current conversations.
// The target model checks every draft word, so a missing word costs speed and never changes the
// output. Each rank lists only words whose output rows it holds, so nothing crosses ranks.

use std::ops::Range;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, OnceLock};

use anyhow::{Result, anyhow, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session, Sm8ScanRows, Sm8ScanTopk,
};
use tracing::{info, warn};

/// Optional file in the pack folder: word ids as little-endian INT32, most used first.
pub const DRAFT_WORDS_FILE: &str = "draft_words.bin";
/// Rows per rank. 544 tiles of 64 rows keep all 108 SMs of an A100 busy to the end of a scan.
const LIST_ROWS: usize = 34_816;
/// Rows of these that hold words learned while serving.
const LEARNED_ROWS: usize = 2_048;

/// Word list of a pack, and the short output head built from it once the 4-bit scan copy exists.
#[derive(Default)]
pub struct DraftList {
    ranking: Vec<i32>,
    head: OnceLock<ShortHead>,
}

struct ShortHead {
    weight: DeviceBuffer,
    scales: DeviceBuffer,
    /// Word of every row, -1 for an empty one.
    d_row_ids: DeviceBuffer,
    /// `[LEARNED_ROWS, 2]` INT32 source and destination rows of the current copy.
    d_pairs: DeviceBuffer,
    k: i32,
    words: Mutex<ListedWords>,
}

impl ShortHead {
    fn rows(&self) -> Sm8ScanRows {
        Sm8ScanRows {
            weight: DevicePtr::from_buf(&self.weight),
            scales: DevicePtr::from_buf(&self.scales),
            n: LIST_ROWS as i32,
            k: self.k,
        }
    }

    fn words(&self) -> Result<MutexGuard<'_, ListedWords>> {
        self.words
            .lock()
            .map_err(|_| anyhow!("draft word list lock poisoned"))
    }
}

impl DraftList {
    /// Reads the ranking of a pack. Without a usable file drafts score the whole vocabulary.
    pub fn open(pack_dir: &Path, vocab_size: usize) -> Self {
        let path = pack_dir.join(DRAFT_WORDS_FILE);
        let ranking = match std::fs::read(&path) {
            Ok(bytes) => parse_ranking(&bytes, vocab_size).unwrap_or_else(|e| {
                warn!(file = %path.display(), error = %e, "ignoring the draft word list");
                Vec::new()
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => {
                warn!(file = %path.display(), error = %e, "cannot read the draft word list");
                Vec::new()
            }
        };
        Self {
            ranking,
            head: OnceLock::new(),
        }
    }

    /// VRAM [`Self::build`] takes for an output head of `vocab_local` rows and width `k`.
    pub fn bytes(&self, vocab_local: usize, k: usize) -> usize {
        // A list only pays off when it is much shorter than the full scan.
        if self.ranking.is_empty() || vocab_local < 2 * LIST_ROWS {
            return 0;
        }
        LIST_ROWS * (k / 2 + k / 64 + 4) + LEARNED_ROWS * 8
    }

    /// Copies the rows of the best-ranked words in `own` out of the full scan copy. Row 0 of
    /// `full` is word `own.start`.
    pub fn build(
        &self,
        sess: &Session,
        full: &Sm8ScanRows,
        own: Range<i32>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.bytes(full.n as usize, full.k as usize) == 0 || self.head.get().is_some() {
            return Ok(());
        }
        let k = full.k as usize;
        let head = ShortHead {
            weight: sess.alloc_zeroed(LIST_ROWS * k / 2, stream)?,
            scales: sess.alloc_buffer(LIST_ROWS * k / 64)?,
            d_row_ids: sess.alloc_buffer(LIST_ROWS * 4)?,
            d_pairs: sess.alloc_buffer(LEARNED_ROWS * 8)?,
            k: full.k,
            words: Mutex::new(ListedWords::new(&self.ranking, own.clone())),
        };
        // NaN scales keep a row out of every ranking until it is written.
        let d_scales = DeviceMutPtr::from_buf(&head.scales);
        ops_mem::memset_async(d_scales, 0xFF, head.scales.len(), stream)?;
        let ids = head.words()?.rows.clone();
        head.d_row_ids.copy_from_host_slice(&ids, stream)?;
        let pairs: Vec<i32> = (0i32..)
            .zip(&ids)
            .filter(|&(_, &word)| word >= 0)
            .flat_map(|(row, &word)| [word - own.start, row])
            .collect();
        let d_pairs = sess.alloc_buffer(pairs.len().max(1) * 4)?;
        d_pairs.copy_from_host_slice(&pairs, stream)?;
        let count = (pairs.len() / 2) as i32;
        full.copy_rows_to(&head.rows(), DevicePtr::from_buf(&d_pairs), count, stream)?;
        ops_mem::stream_sync(stream)?;
        info!(
            first_word = own.start,
            words = count,
            free_rows = LIST_ROWS - pairs.len() / 2,
            "built the short word list for draft steps"
        );
        let _ = self.head.set(head);
        Ok(())
    }

    /// Remembers words that were read or written; [`Self::flush`] adds the missing ones.
    pub fn note(&self, words: &[i32]) -> Result<()> {
        match self.head.get() {
            Some(head) => {
                head.words()?.note(words);
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// Adds noted words to the list, in the place of the oldest learned ones.
    pub fn flush(&self, full: &Sm8ScanRows, stream: OnecatStream) -> Result<()> {
        let Some(head) = self.head.get() else {
            return Ok(());
        };
        let mut words = head.words()?;
        let placed = words.place();
        if placed.is_empty() {
            return Ok(());
        }
        ensure!(placed.len() <= LEARNED_ROWS, "too many new draft words");
        let first = words.own.start;
        let pairs: Vec<i32> = placed
            .iter()
            .flat_map(|&(word, row)| [word - first, row as i32])
            .collect();
        head.d_pairs.copy_from_host_slice(&pairs, stream)?;
        let d_pairs = DevicePtr::from_buf(&head.d_pairs);
        full.copy_rows_to(&head.rows(), d_pairs, placed.len() as i32, stream)?;
        for run in placed.chunk_by(|a, b| b.1 == a.1 + 1) {
            let ids: Vec<i32> = run.iter().map(|&(word, _)| word).collect();
            let dst = DeviceMutPtr::from_buf_offset(&head.d_row_ids, run[0].1 * 4);
            ops_mem::memcpy_h2d_slice_async(dst, &ids, stream)?;
        }
        Ok(())
    }

    /// Ranking over the list by 4-bit scores, or `None` when drafts must score every word.
    pub fn topk(&self, top_k: i32) -> Option<Sm8ScanTopk> {
        self.head.get().map(|head| Sm8ScanTopk {
            rows: head.rows(),
            row_ids: DevicePtr::from_buf(&head.d_row_ids),
            top_k,
        })
    }
}

fn parse_ranking(bytes: &[u8], vocab_size: usize) -> Result<Vec<i32>> {
    ensure!(bytes.len().is_multiple_of(4), "size is not a multiple of 4");
    let mut seen = vec![false; vocab_size];
    let mut ranking = Vec::with_capacity(bytes.len() / 4);
    for word in bytes.chunks_exact(4) {
        let word = i32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        let slot = usize::try_from(word).ok().and_then(|w| seen.get_mut(w));
        let slot = slot.ok_or_else(|| anyhow!("word {word} is outside the vocabulary"))?;
        ensure!(!std::mem::replace(slot, true), "word {word} appears twice");
        ranking.push(word);
    }
    Ok(ranking)
}

/// Which own word sits in which row. The last [`LEARNED_ROWS`] rows are a ring.
struct ListedWords {
    own: Range<i32>,
    rows: Vec<i32>,
    /// Per own word: in the list, or waiting for a row.
    listed: Vec<bool>,
    waiting: Vec<i32>,
    next: usize,
}

impl ListedWords {
    const FIXED_ROWS: usize = LIST_ROWS - LEARNED_ROWS;

    fn new(ranking: &[i32], own: Range<i32>) -> Self {
        let mut rows: Vec<i32> = ranking
            .iter()
            .copied()
            .filter(|word| own.contains(word))
            .take(Self::FIXED_ROWS)
            .collect();
        let mut listed = vec![false; own.len()];
        for &word in &rows {
            listed[(word - own.start) as usize] = true;
        }
        rows.resize(LIST_ROWS, -1);
        Self {
            own,
            rows,
            listed,
            waiting: Vec::new(),
            next: 0,
        }
    }

    fn note(&mut self, words: &[i32]) {
        for &word in words {
            if !self.own.contains(&word) {
                continue;
            }
            let listed = &mut self.listed[(word - self.own.start) as usize];
            if !*listed {
                *listed = true;
                self.waiting.push(word);
            }
        }
    }

    /// Gives every waiting word a row, no row twice, and returns `(word, row)` pairs.
    fn place(&mut self) -> Vec<(i32, usize)> {
        let mut words = std::mem::take(&mut self.waiting);
        for word in words.drain(..words.len().saturating_sub(LEARNED_ROWS)) {
            self.listed[(word - self.own.start) as usize] = false;
        }
        let mut placed = Vec::with_capacity(words.len());
        for word in words {
            let row = Self::FIXED_ROWS + self.next;
            self.next = (self.next + 1) % LEARNED_ROWS;
            let old = std::mem::replace(&mut self.rows[row], word);
            if old >= 0 {
                self.listed[(old - self.own.start) as usize] = false;
            }
            placed.push((word, row));
        }
        placed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const V: i32 = 262_144;

    #[test]
    fn a_rank_lists_its_own_best_ranked_words() {
        let ranking: Vec<i32> = (0..V).rev().collect();
        let list = ListedWords::new(&ranking, V / 2..V);
        assert_eq!(list.rows.len(), LIST_ROWS);
        assert_eq!(list.rows[..3], [V - 1, V - 2, V - 3]);
        assert_eq!(
            list.rows[ListedWords::FIXED_ROWS - 1],
            V - ListedWords::FIXED_ROWS as i32
        );
        assert!(
            list.rows[ListedWords::FIXED_ROWS..]
                .iter()
                .all(|&w| w == -1)
        );
        // The other rank holds none of the first half of this ranking.
        let other = ListedWords::new(&ranking[..100], 0..V / 2);
        assert!(other.rows.iter().all(|&w| w == -1));
    }

    #[test]
    fn missing_words_take_the_oldest_learned_rows() {
        let mut list = ListedWords::new(&[7, 9], 0..V / 2);
        list.note(&[7, 500, V - 1, 501, 500, 9]);
        let base = ListedWords::FIXED_ROWS;
        assert_eq!(list.place(), [(500, base), (501, base + 1)]);
        assert!(list.place().is_empty(), "nothing waits after a flush");
        list.note(&[500, 501]);
        assert!(list.place().is_empty(), "learned words are listed");

        // One more word than there are learned rows: the first of them is dropped again.
        let many: Vec<i32> = (1_000..1_001 + LEARNED_ROWS as i32).collect();
        list.note(&many);
        let placed = list.place();
        assert_eq!(placed.len(), LEARNED_ROWS);
        assert_eq!(placed[0], (1_001, base + 2));
        assert_eq!(placed[LEARNED_ROWS - 1].1, base + 1, "the ring wraps");
        let mut rows: Vec<usize> = placed.iter().map(|p| p.1).collect();
        rows.sort_unstable();
        assert!(rows.iter().copied().eq(base..LIST_ROWS));
        // 500 and 1000 lost their rows, so they count as missing again. Fixed words stay.
        list.note(&[500, 1_000, 7, 9, 1_001]);
        let words: Vec<i32> = list.place().iter().map(|p| p.0).collect();
        assert_eq!(words, [500, 1_000]);
        for (row, &word) in list.rows.iter().enumerate().filter(|&(_, &w)| w >= 0) {
            assert!(list.listed[word as usize], "row {row} holds {word}");
        }
        let used = list.rows.iter().filter(|&&w| w >= 0).count();
        assert_eq!(list.listed.iter().filter(|&&l| l).count(), used);
    }

    #[test]
    fn a_broken_file_is_refused() {
        let file =
            |words: &[i32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        assert_eq!(parse_ranking(&file(&[5, 0, 3]), 6).unwrap(), [5, 0, 3]);
        for bad in [&[5, 6][..], &[-1], &[2, 2]] {
            assert!(parse_ranking(&file(bad), 6).is_err(), "{bad:?}");
        }
        assert!(parse_ranking(&[1, 0, 0], 6).is_err());
        assert_eq!(
            DraftList::open(Path::new("/nonexistent"), 6).bytes(1 << 17, 5632),
            0
        );
    }
}
