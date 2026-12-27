// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Card memory that moves to pinned CPU RAM and back, record by record.
//
// What a model stores for one context block or one snapshot is spread over many buffers. Each is a
// row of equal-size records, and record `n` of every buffer belongs to the same block or snapshot.
// `HostSlab` keeps the same shape in CPU RAM, one buffer after another, so records that are
// neighbours on both sides travel in one copy per buffer. What is the same on every card of a stage
// is in RAM only once: each card saves a part of it, and all of them load it.
//
// Records of blocks that nobody needs can take the place of RAM. Where such a record lies in CPU RAM
// itself, all cards share it as well. Otherwise every card has its own.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::{DeviceBuffer, DeviceMutPtr, HostMutPtr, HostPtr, OnecatStream, PinnedBuf};

use super::meeting::Seat;

/// One buffer on the card, seen as a row of records.
#[derive(Debug, Clone, Copy)]
pub struct RecordRow {
    pub memory: DeviceMutPtr,
    pub record_bytes: usize,
    pub records: usize,
    /// The number of the record that `memory` starts with.
    pub first: usize,
    /// `(n, bytes)`: from the `n`th record here on, all lie this many bytes further.
    pub jump: Option<(usize, usize)>,
    /// Every card of the stage has the same bytes here.
    pub common: bool,
}

impl RecordRow {
    pub fn new(buffer: &DeviceBuffer, record_bytes: usize) -> Self {
        Self {
            memory: DeviceMutPtr::from_buf(buffer),
            record_bytes,
            records: buffer.len() / record_bytes.max(1),
            first: 0,
            jump: None,
            common: false,
        }
    }

    /// The same buffer when its first record has the number `first`.
    #[must_use]
    pub fn numbered_from(self, first: usize) -> Self {
        Self { first, ..self }
    }

    /// Where `count` records from `record` on lie, if all of them are here: one piece, or two around a jump, each with
    /// its records.
    fn at(&self, record: usize, count: usize) -> Result<[(DeviceMutPtr, usize); 2]> {
        match record.checked_sub(self.first) {
            Some(at) if at.saturating_add(count) <= self.records => {
                let (from, further) = self.jump.unwrap_or((usize::MAX, 0));
                let near = from.saturating_sub(at).min(count);
                let start = |at: usize, further: usize| {
                    self.memory.byte_add(at * self.record_bytes + further)
                };
                Ok([
                    (start(at, 0), near),
                    (start(at + near, further), count - near),
                ])
            }
            _ => bail!(
                "records {record}..+{count} are not among the {} from {} on",
                self.records,
                self.first
            ),
        }
    }

    /// The pieces of `run` when its records from `run.host` on are not in RAM but here as well.
    fn between(&self, run: RecordRun) -> Result<Vec<Piece>> {
        let mut pieces = Vec::new();
        let mut card = run.card;
        let ends = self.at(run.host, run.count)?;
        for ((mut stand_in, records), stand_in_ram) in ends.into_iter().zip([false, true]) {
            let parts = self.at(card, records)?;
            for ((from, records), card_ram) in parts.into_iter().zip([false, true]) {
                let bytes = records * self.record_bytes;
                pieces.push(Piece {
                    card: (from, card_ram),
                    stand_in: (stand_in, stand_in_ram),
                    bytes,
                });
                stand_in = stand_in.byte_add(bytes);
            }
            card += records;
        }
        pieces.retain(|piece| piece.bytes > 0);
        Ok(pieces)
    }
}

/// Part of a record or more, on the card and in the block that stands in for RAM. What lies behind a
/// jump is in CPU RAM (`true`).
#[derive(Debug, Clone, Copy)]
struct Piece {
    card: End,
    stand_in: End,
    bytes: usize,
}

/// Where a piece starts, and whether that is in CPU RAM.
type End = (DeviceMutPtr, bool);

fn copy(from: End, to: End, bytes: usize, stream: OnecatStream) -> Result<()> {
    let (src, dst) = (from.0.into(), to.0);
    match (from.1, to.1) {
        (_, true) => ops_mem::memcpy_d2h_ptr_async(dst, src, bytes, stream)?,
        (true, false) => ops_mem::memcpy_h2d_ptr_async(dst, src, bytes, stream)?,
        (false, false) => ops_mem::memcpy_d2d_async(dst, src, bytes, stream)?,
    }
    Ok(())
}

/// Everything a stage has to keep to resume a prompt later.
#[derive(Debug, Clone, Default)]
pub struct HostTierView {
    /// One record per context block.
    pub blocks: Vec<RecordRow>,
    /// One record per state slot.
    pub snapshots: Vec<RecordRow>,
    /// Cards that share the blocks between them, and which of them this is (`(1, 0)` when every
    /// card has all blocks). Card `r` of `n` holds block `b` when `b % n == r`, as record `b / n`.
    pub block_shards: (usize, usize),
}

/// Bytes of one record over all rows.
pub fn record_bytes(rows: &[RecordRow]) -> usize {
    rows.iter().map(|row| row.record_bytes).sum()
}

/// CPU RAM for one record of `rows`, for each of `cards` cards that share what is the same on all of them.
pub fn ram_per_card(rows: &[RecordRow], cards: usize) -> usize {
    let bytes = |common| {
        let rows = rows.iter().filter(|row| row.common == common);
        rows.map(|row| row.record_bytes).sum::<usize>()
    };
    bytes(false) + bytes(true).div_ceil(cards.max(1))
}

/// `count` records from `card` on the card and from `host` in RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordRun {
    pub card: usize,
    pub host: usize,
    pub count: usize,
}

/// Joins moves `(card record, RAM record)` that follow each other on both sides. Order is kept: a
/// RAM record may be written twice, and the last one counts.
pub fn join_neighbours(moves: impl IntoIterator<Item = (usize, usize)>) -> Vec<RecordRun> {
    let mut runs: Vec<RecordRun> = Vec::new();
    for (card, host) in moves {
        match runs.last_mut() {
            Some(run) if card == run.card + run.count && host == run.host + run.count => {
                run.count += 1;
            }
            _ => runs.push(RecordRun {
                card,
                host,
                count: 1,
            }),
        }
    }
    runs
}

/// Pinned CPU RAM for `records` records of some rows.
pub struct HostSlab {
    rows: Vec<Place>,
    records: usize,
    own: PinnedBuf<u8>,
    /// The same memory for all cards of the stage.
    common: Arc<PinnedBuf<u8>>,
}

/// Where the records of a row are in RAM.
#[derive(Debug, Clone, Copy)]
struct Place {
    row: RecordRow,
    /// In `own` or in `common`.
    start: usize,
    /// One of the cards that share a row saves it.
    saves: bool,
}

/// Lays `records` records of every row out in the two memories, for the card `card` of `cards`. Also
/// returns what the memories need. The cards save about as many bytes each.
fn places(
    rows: Vec<RecordRow>,
    records: usize,
    (card, cards): (usize, usize),
) -> (Vec<Place>, [usize; 2]) {
    let common = rows.iter().filter(|row| row.common);
    let common = common.map(|row| row.record_bytes).sum::<usize>().max(1);
    let mut ends = [0usize; 2];
    let places = rows.into_iter().map(|row| {
        let end = &mut ends[usize::from(row.common)];
        let before = *end;
        *end += row.record_bytes;
        Place {
            row,
            start: before * records,
            saves: !row.common || before * cards / common == card,
        }
    });
    let places = places.collect();
    (places, ends.map(|bytes| bytes * records))
}

fn pin(bytes: usize) -> Result<PinnedBuf<u8>> {
    PinnedBuf::zeroed(bytes.max(1))
        .with_context(|| format!("no room to pin {:.1} GB of CPU RAM", bytes as f64 / 1e9))
}

impl HostSlab {
    /// RAM for one card, or for a stage whose cards all call this with their seats.
    pub fn alloc(rows: Vec<RecordRow>, records: usize, seat: Option<&Seat>) -> Result<Self> {
        let place = seat.map_or((0, 1), |seat| (seat.card(), seat.cards()));
        let (rows, [own, common]) = places(rows, records, place);
        // The first card pins what all of them use.
        let made = match place.0 {
            0 => Some(Arc::new(pin(common)?)),
            _ => None,
        };
        let made = match seat {
            Some(seat) => seat.meet(made)?.into_iter().flatten().next(),
            None => made,
        };
        let made = made.context("the first card has pinned nothing for the others")?;
        ensure!(
            made.len() == common.max(1),
            "the cards of a stage want {} and {common} bytes of the same CPU RAM",
            made.len()
        );
        Ok(Self {
            rows,
            records,
            own: pin(own)?,
            common: made,
        })
    }

    #[inline]
    pub fn records(&self) -> usize {
        self.records
    }

    fn memory(&self, place: &Place) -> &PinnedBuf<u8> {
        if place.row.common {
            &self.common
        } else {
            &self.own
        }
    }

    fn check(&self, run: RecordRun) -> Result<()> {
        if run.host.saturating_add(run.count) > self.records {
            bail!("{run:?} is outside of {} records in CPU RAM", self.records);
        }
        Ok(())
    }

    /// Queues the copy of this card's part of `run` to RAM.
    pub fn save(&self, run: RecordRun, stream: OnecatStream) -> Result<()> {
        self.check(run)?;
        for place in self.rows.iter().filter(|place| place.saves) {
            let mut host = place.start + run.host * place.row.record_bytes;
            for (card, records) in place.row.at(run.card, run.count)? {
                let bytes = records * place.row.record_bytes;
                let to = self.memory(place).as_host_mut_ptr().byte_add(host);
                ops_mem::memcpy_d2h_host_async(to, card.into(), bytes, stream)?;
                host += bytes;
            }
        }
        Ok(())
    }

    /// Queues the copy of `run` from RAM to the card. Every card must have saved its part.
    pub fn load(&self, run: RecordRun, stream: OnecatStream) -> Result<()> {
        self.check(run)?;
        for place in &self.rows {
            let mut host = place.start + run.host * place.row.record_bytes;
            for (card, records) in place.row.at(run.card, run.count)? {
                let bytes = records * place.row.record_bytes;
                let from = self.memory(place).as_host_ptr().byte_add(host);
                ops_mem::memcpy_h2d_host_async(card, from, bytes, stream)?;
                host += bytes;
            }
        }
        Ok(())
    }

    /// Queues the copy of this card's part of `run` into records that hold nothing now, from `run.host`
    /// on. No target may be a source.
    pub fn save_to_blocks(&self, run: RecordRun, stream: OnecatStream) -> Result<()> {
        for place in &self.rows {
            for piece in place.row.between(run)? {
                if place.saves || !piece.stand_in.1 {
                    copy(piece.card, piece.stand_in, piece.bytes, stream)?;
                }
            }
        }
        Ok(())
    }

    /// Queues the copy back. Every card must have saved its part.
    pub fn load_from_blocks(&self, run: RecordRun, stream: OnecatStream) -> Result<()> {
        for place in &self.rows {
            for piece in place.row.between(run)? {
                copy(piece.stand_in, piece.card, piece.bytes, stream)?;
            }
        }
        Ok(())
    }

    /// The records in RAM of every row that is the same on all cards.
    #[cfg(test)]
    pub(crate) fn common_rows(&self) -> impl Iterator<Item = &[u8]> {
        let rows = self.rows.iter().filter(|place| place.row.common);
        rows.map(|p| &self.common[p.start..p.start + self.records * p.row.record_bytes])
    }
}

/// Queues the copy of one record of every row into `host`, packed one after another.
pub fn save_packed(
    rows: &[RecordRow],
    record: usize,
    host: HostMutPtr,
    stream: OnecatStream,
) -> Result<usize> {
    let mut end = 0usize;
    for row in rows {
        if host.is_null() {
            bail!("record {record} has nowhere to go in CPU RAM");
        }
        for (card, records) in row.at(record, 1)? {
            let (to, bytes) = (host.byte_add(end), records * row.record_bytes);
            ops_mem::memcpy_d2h_host_async(to, card.into(), bytes, stream)?;
            end += bytes;
        }
    }
    Ok(end)
}

/// Queues the copy back of what [`save_packed`] wrote.
pub fn load_packed(
    rows: &[RecordRow],
    record: usize,
    host: HostPtr,
    stream: OnecatStream,
) -> Result<usize> {
    let mut end = 0usize;
    for row in rows {
        if host.is_null() {
            bail!("record {record} is not in CPU RAM");
        }
        for (card, records) in row.at(record, 1)? {
            let (from, bytes) = (host.byte_add(end), records * row.record_bytes);
            ops_mem::memcpy_h2d_host_async(card, from, bytes, stream)?;
            end += bytes;
        }
    }
    Ok(end)
}

#[cfg(test)]
mod tests {
    use r80_ops::DeviceMutPtr;

    use super::{RecordRow, RecordRun, join_neighbours, places, ram_per_card};

    #[test]
    fn records_are_found_by_their_number() {
        let row = RecordRow {
            memory: DeviceMutPtr::null().byte_add(1_000),
            record_bytes: 100,
            records: 4,
            first: 0,
            jump: None,
            common: false,
        };
        let from = |row: RecordRow, record, count| {
            let [(at, here), (_, further)] = row.at(record, count).ok()?;
            assert_eq!((here, further), (count, 0));
            Some(at.as_mut_ptr() as usize)
        };
        assert_eq!(from(row, 3, 1), Some(1_300));
        assert_eq!(from(row, 3, 2), None);
        let kept = row.numbered_from(9);
        assert_eq!(from(kept, 9, 4), Some(1_000));
        assert_eq!(from(kept, 12, 1), Some(1_300));
        assert_eq!((from(kept, 8, 1), from(kept, 13, 1)), (None, None));
    }

    #[test]
    fn records_behind_a_jump_lie_further_on() -> anyhow::Result<()> {
        let row = RecordRow {
            memory: DeviceMutPtr::null().byte_add(1_000),
            record_bytes: 100,
            records: 10,
            first: 0,
            jump: Some((4, 5_000)),
            common: false,
        };
        let at = |record, count| -> anyhow::Result<Vec<(usize, usize)>> {
            let pieces = row.at(record, count)?.into_iter();
            Ok(pieces
                .filter(|p| p.1 > 0)
                .map(|(at, records)| (at.as_mut_ptr() as usize, records))
                .collect())
        };
        assert_eq!(at(1, 3)?, [(1_100, 3)]);
        assert_eq!(at(2, 5)?, [(1_200, 2), (6_400, 3)]);
        assert_eq!(at(4, 1)?, [(6_400, 1)]);
        assert_eq!(at(9, 1)?, [(6_900, 1)]);
        assert!(at(9, 2).is_err());
        Ok(())
    }

    #[test]
    fn blocks_stand_in_for_ram_on_either_side_of_the_jump() -> anyhow::Result<()> {
        // Records 0-5 on the card at 1,000, records 6-11 in RAM from 9,600 on.
        let row = RecordRow {
            memory: DeviceMutPtr::null().byte_add(1_000),
            record_bytes: 100,
            records: 12,
            first: 0,
            jump: Some((6, 8_000)),
            common: true,
        };
        let pieces = |card, host, count| -> anyhow::Result<Vec<_>> {
            let pieces = row.between(RecordRun { card, host, count })?;
            let at = |(to, in_ram): super::End| (to.as_mut_ptr() as usize, in_ram);
            Ok(pieces
                .iter()
                .map(|p| (at(p.card), at(p.stand_in), p.bytes))
                .collect())
        };
        // Records 0-3 and 4-7: the last two of these are in RAM.
        assert_eq!(
            pieces(0, 4, 4)?,
            [
                ((1_000, false), (1_400, false), 200),
                ((1_200, false), (9_600, true), 200)
            ]
        );
        assert_eq!(pieces(1, 8, 3)?, [((1_100, false), (9_800, true), 300)]);
        assert_eq!(
            pieces(5, 0, 2)?,
            [
                ((1_500, false), (1_000, false), 100),
                ((9_600, true), (1_100, false), 100)
            ]
        );
        assert!(
            row.between(RecordRun {
                card: 0,
                host: 10,
                count: 3
            })
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn neighbours_on_both_sides_travel_together() {
        let runs = join_neighbours([(5, 0), (6, 1), (7, 2), (8, 9), (7, 10), (3, 11), (4, 12)]);
        let run = |card, host, count| RecordRun { card, host, count };
        assert_eq!(
            runs,
            [run(5, 0, 3), run(8, 9, 1), run(7, 10, 1), run(3, 11, 2)]
        );
        assert!(join_neighbours([]).is_empty());
    }

    #[test]
    fn a_ram_record_written_twice_keeps_its_order() {
        let runs = join_neighbours([(1, 4), (2, 4), (3, 5)]);
        let run = |card, host, count| RecordRun { card, host, count };
        assert_eq!(runs, [run(1, 4, 1), run(2, 4, 2)]);
    }

    fn rows(sizes: &[(usize, bool)]) -> Vec<RecordRow> {
        let row = |&(record_bytes, common)| RecordRow {
            memory: DeviceMutPtr::null(),
            record_bytes,
            records: 10,
            first: 0,
            jump: None,
            common,
        };
        sizes.iter().map(row).collect()
    }

    #[test]
    fn rows_follow_each_other_without_gap_or_overlap() {
        let mixed = rows(&[(8_192, true), (512, false), (2_048, true), (128, false)]);
        let (at, bytes) = places(mixed.clone(), 10, (0, 1));
        let starts: Vec<usize> = at.iter().map(|p| p.start).collect();
        assert_eq!(starts, [0, 0, 81_920, 5_120]);
        assert_eq!(bytes, [6_400, 102_400]);
        assert!(at.iter().all(|p| p.saves));
        assert_eq!(ram_per_card(&mixed, 1), 10_880);
        assert_eq!(ram_per_card(&mixed, 3), 640 + 3_414);
    }

    #[test]
    fn every_common_row_is_saved_by_one_card_and_all_have_as_much_to_do() {
        const CARDS: usize = 3;
        let layer = [(4_096, true), (1_024, true), (128, true)];
        let mut sizes = layer.repeat(60);
        sizes.push((9_999, false));
        let saved: Vec<Vec<bool>> = (0..CARDS)
            .map(|card| {
                let (at, _) = places(rows(&sizes), 7, (card, CARDS));
                at.iter().map(|p| p.saves).collect()
            })
            .collect();
        for (row, &(_, common)) in sizes.iter().enumerate() {
            let savers = saved.iter().filter(|card| card[row]).count();
            assert_eq!(savers, if common { 1 } else { CARDS });
        }
        let each = 60 * 5_248 / CARDS;
        for card in saved {
            let bytes: usize = card
                .iter()
                .zip(&sizes)
                .filter(|(on, _)| **on)
                .map(|(_, s)| s.0)
                .sum();
            assert!((bytes - 9_999).abs_diff(each) <= 5_248, "{bytes}");
        }
    }
}
