// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 context that the card has no room for: rows of the last blocks lie in CPU RAM.
//
// Blocks never move. The rows of those without room on the card are behind all others in a layer's bank, in pinned CPU
// RAM, and kernels use copies of them on the card:
//   short steps      want few rows, mostly those that the steps before wanted: a cache for all layers together.
//   prompt chunks    want nearly all of them: a mirror of one layer's rows in RAM, which the copy engine fills while the
//                    card computes the layer before.
// Both live in the same memory, the pool. Every bank shows it at addresses of its own: as its places in the cache a
// quarter, by the layer's seat in its group of layers with the same picks, and as its mirror a half, by turns.
//
// All cards of a stage hold the same rows, so there is one copy of them in RAM: the first card makes it, the banks of
// the others show it too, and each card writes the same bytes to it.

use std::ops::Range;
use std::sync::OnceLock;

use anyhow::{Result, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::mla_sparse as ops_sparse;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, MappedMemory, MappedPart, OnecatMlaSparseRowBank,
    OnecatMlaSparseTiers, OnecatStream, Session, Stream,
};

use super::cache::RowBank;
use super::shape::ROW_ARRAYS;

/// The longest step that reads rows in RAM through the cache.
pub(super) const CACHED_TOKENS: usize = 256;
/// The most layers with the same picks.
const SEATS: usize = 4;
const HALVES: usize = 2;
const WAYS: usize = 8;
/// Bytes of a place in the tables of the cache: what it holds, and an entry of the list of rows to fetch.
const TABLE_BYTES: usize = 16;
const STATE_BYTES: usize = 16;
/// The mirror grows in steps of this many rows, so that a quarter of the pool is a whole number of granules.
const MIRROR_STEP: usize = 65_536;
/// Copies per layer and array, at most. Blocks that nobody asked for go along to stay below it.
const RUNS_MAX: usize = 16;

/// How the rows of the pages are split between card and RAM, and where the copies are in every bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TierPlan {
    granule: usize,
    /// Rows of the pages on the card and in RAM.
    pub(super) card_rows: usize,
    pub(super) ram_rows: usize,
    mirror_rows: usize,
    /// First rows in a bank.
    places: usize,
    mirror: usize,
    pub(super) ram: usize,
}

fn whole(bytes: usize, granule: usize) -> usize {
    bytes.next_multiple_of(granule)
}

fn mirror_rows(ram_rows: usize) -> usize {
    ram_rows.next_multiple_of(MIRROR_STEP)
}

/// Bytes of the pool's pieces for one array, and whether the mirror is made of the cache's quarters. Memory can only be
/// shown in whole pieces, so quarters that do not fill theirs cannot follow each other.
fn pieces(row_bytes: usize, mirror_rows: usize, granule: usize) -> (usize, usize, bool) {
    let (quarter, half) = (mirror_rows / HALVES * row_bytes, mirror_rows * row_bytes);
    let shared = quarter.is_multiple_of(granule);
    (whole(quarter, granule), whole(half, granule), shared)
}

impl TierPlan {
    /// `own_rows`: what a bank keeps on the card, `card_rows` of the pages first.
    pub(super) fn new(
        granule: usize,
        own_rows: usize,
        card_rows: usize,
        ram_rows: usize,
    ) -> Result<Self> {
        // Every array starts a part at a granule, the one with the shortest rows too.
        let shortest = ROW_ARRAYS.into_iter().min().unwrap_or(1);
        ensure!(
            granule.is_multiple_of(shortest),
            "a granule of {granule} bytes holds no whole number of rows"
        );
        let step = granule / shortest;
        let mirror_rows = mirror_rows(ram_rows);
        let places = own_rows.next_multiple_of(step);
        let mirror = (places + mirror_rows / HALVES).next_multiple_of(step);
        Ok(Self {
            granule,
            card_rows,
            ram_rows,
            mirror_rows,
            places,
            mirror,
            ram: (mirror + mirror_rows).next_multiple_of(step),
        })
    }

    /// Card memory of a bank with `own_rows` rows.
    pub(super) fn bank_bytes(granule: usize, own_rows: usize) -> usize {
        ROW_ARRAYS
            .iter()
            .map(|b| whole(own_rows * b, granule))
            .sum()
    }

    /// Card memory of what `ram_rows` rows in RAM need beside the banks.
    pub(super) fn pool_bytes(granule: usize, ram_rows: usize) -> usize {
        let rows = mirror_rows(ram_rows);
        let arrays: usize = ROW_ARRAYS
            .iter()
            .map(|&b| match pieces(b, rows, granule) {
                (quarter, _, true) => SEATS * quarter,
                (quarter, half, false) => SEATS * quarter + HALVES * half,
            })
            .sum();
        arrays + sets(rows) * WAYS * TABLE_BYTES + STATE_BYTES
    }
}

/// Sets of the cache: as many places as a quarter of the pool has rows for.
fn sets(mirror_rows: usize) -> usize {
    let sets = mirror_rows / HALVES / WAYS;
    if sets.is_power_of_two() {
        sets
    } else {
        sets.next_power_of_two() / 2
    }
}

/// The pool's memory for one array of the banks.
struct PoolArray {
    memory: DeviceBuffer,
    /// Offsets of a seat's places and of the pieces of a half, and what each piece takes.
    seats: Vec<usize>,
    halves: Vec<Vec<usize>>,
    quarter: usize,
    half_piece: usize,
}

impl PoolArray {
    fn new(sess: &Session, plan: &TierPlan, row_bytes: usize) -> Result<Self> {
        let (quarter, half, shared) = pieces(row_bytes, plan.mirror_rows, plan.granule);
        let mut sizes = vec![quarter; SEATS];
        if !shared {
            sizes.extend([half; HALVES]);
        }
        let mut at = 0;
        let parts: Vec<MappedPart<'_>> = sizes
            .iter()
            .map(|&nbytes| {
                at += nbytes;
                MappedPart {
                    offset: at - nbytes,
                    nbytes,
                    memory: MappedMemory::Card,
                }
            })
            .collect();
        let offsets: Vec<usize> = parts.iter().map(|p| p.offset).collect();
        let (seats, own) = offsets.split_at(SEATS);
        Ok(Self {
            memory: DeviceBuffer::mapped(sess, &parts, at)?,
            seats: seats.to_vec(),
            halves: if shared {
                seats.chunks(SEATS / HALVES).map(<[_]>::to_vec).collect()
            } else {
                own.iter().map(|&at| vec![at]).collect()
            },
            quarter,
            half_piece: if shared { quarter } else { half },
        })
    }
}

/// A layer among those with the same picks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Seat {
    group: usize,
    place: usize,
}

/// Every layer's seat and the layers of every group. A search opens a group.
fn seats(searches: &[bool]) -> Result<(Vec<Seat>, Vec<Range<usize>>)> {
    let mut groups: Vec<Range<usize>> = Vec::new();
    for (layer, &own) in searches.iter().enumerate() {
        match groups.last_mut() {
            Some(group) if !own => group.end = layer + 1,
            _ => groups.push(layer..layer + 1),
        }
    }
    let widest = groups.iter().map(Range::len).max().unwrap_or(0);
    ensure!(
        widest <= SEATS,
        "{widest} layers share their picks, and the cache of rows has {SEATS} seats"
    );
    let seats = groups
        .iter()
        .enumerate()
        .flat_map(|(group, layers)| (0..layers.len()).map(move |place| Seat { group, place }))
        .collect();
    Ok((seats, groups))
}

/// Joins sorted blocks to at most `most` runs `(first, blocks)`, across the narrowest gaps.
fn runs_of(blocks: &[usize], most: usize) -> Vec<(usize, usize)> {
    let mut gaps: Vec<usize> = (1..blocks.len())
        .filter(|&i| blocks[i] > blocks[i - 1] + 1)
        .collect();
    gaps.sort_by_key(|&i| std::cmp::Reverse(blocks[i] - blocks[i - 1]));
    gaps.truncate(most.saturating_sub(1));
    gaps.sort_unstable();
    gaps.push(blocks.len());
    let mut first = 0;
    let mut runs = Vec::with_capacity(gaps.len());
    for end in gaps {
        if end > first {
            runs.push((blocks[first], blocks[end - 1] + 1 - blocks[first]));
        }
        first = end;
    }
    runs
}

/// Where the arrays of a bank have their rows in CPU RAM.
pub(super) type InRam = [DevicePtr; ROW_ARRAYS.len()];

/// The pool, the tables of the cache, and the copies on their way to the mirror.
pub(super) struct RowTiers {
    pub(super) plan: TierPlan,
    block_size: usize,
    seats: Vec<Seat>,
    groups: Vec<Range<usize>>,
    pool: Vec<PoolArray>,
    sets: usize,
    places: DeviceBuffer, // [sets, 8] UINT64
    missed: DeviceBuffer, // [sets * 8, 2] INT32
    state: DeviceBuffer,  // [4] INT32
    copies: Stream,
    /// The rows of a half are there, and the last kernel that reads them is through.
    ready: [Event; HALVES],
    done: [Event; HALVES],
    /// Blocks in RAM that the prompt chunk at hand reads or writes: first one and how many.
    runs: Vec<(usize, usize)>,
    /// The step at hand has all its rows on the card, and needs no cache.
    none_in_ram: bool,
    /// What the cache says no longer holds.
    stale: bool,
}

impl RowTiers {
    pub(super) fn new(
        sess: &Session,
        plan: TierPlan,
        block_size: usize,
        searches: &[bool],
        stream: OnecatStream,
    ) -> Result<Self> {
        let (seats, groups) = seats(searches)?;
        let sets = sets(plan.mirror_rows);
        let event = || Event::new(sess, false);
        // The first step has number 1, so that places nobody took are older.
        let state = sess.alloc_buffer(STATE_BYTES)?;
        state.copy_from_host_slice(&[1i32, 0, 0, 0], stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(Self {
            plan,
            block_size,
            seats,
            groups,
            pool: ROW_ARRAYS
                .iter()
                .map(|&bytes| PoolArray::new(sess, &plan, bytes))
                .collect::<Result<_>>()?,
            sets,
            places: sess.alloc_zeroed(sets * WAYS * 8, stream)?,
            missed: sess.alloc_zeroed(sets * WAYS * 8, stream)?,
            state,
            copies: Stream::new(sess, false)?,
            ready: [event()?, event()?],
            done: [event()?, event()?],
            runs: Vec::new(),
            none_in_ram: false,
            stale: false,
        })
    }

    /// Where the rows in CPU RAM start in every array of a bank.
    pub(super) fn in_ram(&self, bank: &RowBank) -> InRam {
        let rows = self.plan.ram;
        let at = |(buffer, bytes)| DevicePtr::from_buf_offset(buffer, rows * bytes);
        bank.arrays().map(at)
    }

    /// The bank of `layer` with `own_rows` rows on the card. Its rows in RAM are new, or those `of_first`, the bank
    /// of the stage's first card.
    pub(super) fn bank(
        &self,
        sess: &Session,
        layer: usize,
        own_rows: usize,
        of_first: Option<InRam>,
        stream: OnecatStream,
    ) -> Result<RowBank> {
        let (plan, seat) = (&self.plan, self.seats[layer]);
        let array = |index: usize| -> Result<DeviceBuffer> {
            let (bytes, pool) = (ROW_ARRAYS[index], &self.pool[index]);
            let own = |first: usize, rows: usize, memory| MappedPart {
                offset: first * bytes,
                nbytes: whole(rows * bytes, plan.granule),
                memory,
            };
            let shown = |offset: usize, nbytes: usize, at: usize| MappedPart {
                offset,
                nbytes,
                memory: MappedMemory::SameAs(&pool.memory, at),
            };
            let mut parts = vec![
                own(0, own_rows, MappedMemory::Card),
                shown(plan.places * bytes, pool.quarter, pool.seats[seat.place]),
            ];
            for (piece, &at) in pool.halves[layer % HALVES].iter().enumerate() {
                let offset = plan.mirror * bytes + piece * pool.half_piece;
                parts.push(shown(offset, pool.half_piece, at));
            }
            let in_ram =
                of_first.map_or(MappedMemory::Ram, |at| MappedMemory::At(at[index].as_ptr()));
            parts.push(own(plan.ram, plan.ram_rows, in_ram));
            let end = parts.last().map_or(0, |p| p.offset + p.nbytes);
            let buffer = DeviceBuffer::mapped(sess, &parts, end)?;
            for part in &parts {
                if matches!(part.memory, MappedMemory::Card | MappedMemory::Ram) {
                    let start = DeviceMutPtr::from_buf_offset(&buffer, part.offset);
                    ops_mem::memset_async(start, 0, part.nbytes, stream)?;
                }
            }
            Ok(buffer)
        };
        Ok(RowBank {
            latent: array(0)?,
            rotary: array(1)?,
            scales: array(2)?,
        })
    }

    /// Whether the step at hand, of `tokens` tokens, reads rows in RAM through the cache. Such steps make their lists
    /// anew for every group of layers.
    pub(super) fn caches(&self, tokens: usize) -> bool {
        tokens <= CACHED_TOKENS && !self.none_in_ram
    }

    /// Where kernels find the rows of `layer`, through the cache or not. Long steps for which nobody filled the mirror,
    /// such as captured ones, read the rows from CPU RAM: slow, and right.
    pub(super) fn describe(&self, layer: usize, cached: bool) -> OnecatMlaSparseTiers {
        let plan = &self.plan;
        let place = OnecatMlaSparseTiers {
            card_rows: plan.card_rows as i32,
            ram_first: plan.ram as i32,
            ram_rows: plan.ram_rows as i32,
            ..Default::default()
        };
        if cached {
            OnecatMlaSparseTiers {
                cache_first: plan.places as i32,
                cache_sets: self.sets as i32,
                cache_group: self.seats[layer].group as i32,
                cache_places: self.places.as_mut_ptr(),
                cache_missed: DeviceMutPtr::from_buf(&self.missed).as_typed_mut_ptr::<i32>(),
                cache_state: DeviceMutPtr::from_buf(&self.state).as_typed_mut_ptr::<i32>(),
                ..place
            }
        } else if self.mirrors() {
            OnecatMlaSparseTiers {
                mirror_first: plan.mirror as i32,
                ..place
            }
        } else {
            place
        }
    }

    /// The cache as a whole, for a program that takes rows out of it.
    pub(super) fn whole_cache(&self) -> OnecatMlaSparseTiers {
        self.describe(0, true)
    }

    pub(super) fn num_groups(&self) -> i32 {
        self.groups.len() as i32
    }

    pub(super) fn opens_group(&self, layer: usize) -> bool {
        self.seats[layer].place == 0
    }

    /// Brings the rows that the lists at hand did not find in the cache, for all layers of a group.
    pub(super) fn fetch(
        &self,
        banks: &[RowBank],
        layer: usize,
        tiers: &OnecatMlaSparseTiers,
        stream: OnecatStream,
    ) -> Result<()> {
        let layers = self.groups[self.seats[layer].group].clone();
        let banks: Vec<OnecatMlaSparseRowBank> = banks[layers]
            .iter()
            .map(|bank| OnecatMlaSparseRowBank {
                latent_u4: bank.latent.as_mut_ptr(),
                rotary_u8: bank.rotary.as_mut_ptr(),
                scales_fp32: bank.scales_mut(),
            })
            .collect();
        ops_sparse::attn_mla_sparse_row_fetch_int4(&banks, tiers, stream)
    }

    /// Rows in RAM changed by other means than a step.
    pub(super) fn forget(&mut self) {
        self.stale = true;
    }

    /// Before a step of `tokens` tokens, outside of any captured part of it. `blocks` are those its sequences have. A
    /// graph is captured once for all steps, so nobody knows them.
    pub(super) fn prepare(
        &mut self,
        tokens: usize,
        blocks: Option<impl Iterator<Item = usize>>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.runs.clear();
        let on_card = self.plan.card_rows / self.block_size;
        let in_ram = blocks.map(|blocks| blocks.filter_map(|b| b.checked_sub(on_card)));
        let in_ram: Option<Vec<usize>> = in_ram.map(Iterator::collect);
        self.none_in_ram = in_ram.as_ref().is_some_and(Vec::is_empty);
        if self.caches(tokens) {
            if std::mem::take(&mut self.stale) {
                // The copies of a chunk that was given up halfway may still be on their way.
                for ready in &self.ready {
                    ops_mem::stream_wait_event(stream, ready)?;
                }
                self.places.memset(0, stream)?;
            }
            return Ok(());
        }
        let mut in_ram = in_ram.unwrap_or_default();
        in_ram.sort_unstable();
        in_ram.dedup();
        self.runs = runs_of(&in_ram, RUNS_MAX);
        if !self.runs.is_empty() {
            self.stale = true;
            // Steps before this one still use the pool as a cache.
            for done in &self.done {
                ops_mem::event_record(done, stream)?;
            }
        }
        Ok(())
    }

    /// Whether the step at hand brings the rows of each layer to its mirror.
    pub(super) fn mirrors(&self) -> bool {
        !self.runs.is_empty()
    }

    pub(super) fn half(layer: usize) -> usize {
        layer % HALVES
    }

    /// Queues the copy of a layer's rows, as soon as its half of the pool is free.
    pub(super) fn bring(&self, bank: &RowBank, layer: usize) -> Result<()> {
        let (half, stream) = (Self::half(layer), self.copies.raw());
        ops_mem::stream_wait_event(stream, &self.done[half])?;
        for (buffer, bytes) in bank.arrays() {
            for &(first, blocks) in &self.runs {
                let (row, rows) = (first * self.block_size, blocks * self.block_size);
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(buffer, (self.plan.mirror + row) * bytes),
                    DevicePtr::from_buf_offset(buffer, (self.plan.ram + row) * bytes),
                    rows * bytes,
                    stream,
                )?;
            }
        }
        ops_mem::event_record(&self.ready[half], stream)
    }

    /// Kernels queued from now on find the rows of `layer` in its mirror.
    pub(super) fn await_rows(&self, layer: usize, stream: OnecatStream) -> Result<()> {
        ops_mem::stream_wait_event(stream, &self.ready[Self::half(layer)])
    }

    /// The last kernel that reads the mirror of `layer` is queued.
    pub(super) fn release_rows(&self, layer: usize, stream: OnecatStream) -> Result<()> {
        ops_mem::event_record(&self.done[Self::half(layer)], stream)
    }
}

/// Fails if pinning `copies` times `bytes` would leave the machine short of memory.
pub(super) fn check_ram(bytes: usize, copies: usize) -> Result<()> {
    const SPARE: usize = 8 << 30;
    // All cards of a stage go by what was free before the first of them pinned anything.
    static AVAILABLE: OnceLock<Option<usize>> = OnceLock::new();
    let available = AVAILABLE.get_or_init(|| {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        available_ram(&meminfo)
    });
    let (Some(available), true) = (*available, bytes > 0) else {
        return Ok(());
    };
    let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
    ensure!(
        bytes * copies + SPARE <= available,
        "the context rows without room on the cards need {:.1} GiB of CPU RAM, and {:.1} GiB are available, of which \
         {:.0} GiB stay free: lower --max-context",
        gib(bytes * copies),
        gib(available),
        gib(SPARE)
    );
    Ok(())
}

fn available_ram(meminfo: &str) -> Option<usize> {
    let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: usize = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib << 10)
}

/// The blocks of a step's sequences: row `s` of `table` has those of sequence `s`, whose last token is at `ends[s]`.
pub(super) fn blocks_in_use<'a>(
    table: &'a [i32],
    blocks_per_row: usize,
    ends: impl Iterator<Item = usize> + 'a,
    block_size: usize,
) -> impl Iterator<Item = usize> + 'a {
    table
        .chunks(blocks_per_row.max(1))
        .zip(ends)
        .flat_map(move |(row, last)| &row[..(last / block_size + 1).min(row.len())])
        .filter_map(|&b| usize::try_from(b).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn parts_of_a_bank_start_at_granules_and_do_not_touch() -> Result<()> {
        for (own, ram) in [
            (1, 1),
            (300_000, 224_016),
            (262_144, 262_160),
            (700_000, 65_536),
        ] {
            let plan = TierPlan::new(2 * MIB, own, own.min(200_000), ram)?;
            for bytes in ROW_ARRAYS {
                for first in [plan.places, plan.mirror, plan.ram] {
                    assert!((first * bytes).is_multiple_of(2 * MIB));
                }
                let (quarter, half, _) = pieces(bytes, plan.mirror_rows, 2 * MIB);
                assert!(whole(own * bytes, 2 * MIB) <= plan.places * bytes);
                assert!(plan.places * bytes + quarter <= plan.mirror * bytes);
                assert!(plan.mirror * bytes + half <= plan.ram * bytes);
                assert!(sets(plan.mirror_rows) * WAYS * bytes <= quarter);
            }
            assert!(plan.mirror_rows >= ram && plan.mirror_rows < ram + MIRROR_STEP);
        }
        Ok(())
    }

    #[test]
    fn the_pool_is_small() {
        // 224K rows in RAM: two mirrors of 256K rows with 320 bytes of values each, and little else.
        let bytes = TierPlan::pool_bytes(2 * MIB, 224_016);
        let values = 2 * 262_144 * 320;
        assert!((values..values + 20 * MIB).contains(&bytes), "{bytes}");
        assert_eq!(sets(262_144), 16_384);
        assert_eq!(sets(5 * 65_536), 16_384);
    }

    #[test]
    fn layers_sit_in_the_group_of_their_search() -> Result<()> {
        let (at, groups) = seats(&[true, true, true, false, false, false, true, false])?;
        assert_eq!(groups, [0..1, 1..2, 2..6, 6..8]);
        let found: Vec<_> = at.iter().map(|s| (s.group, s.place)).collect();
        let want = [
            (0, 0),
            (1, 0),
            (2, 0),
            (2, 1),
            (2, 2),
            (2, 3),
            (3, 0),
            (3, 1),
        ];
        assert_eq!(found, want);
        assert!(seats(&[true, false, false, false, false]).is_err());
        Ok(())
    }

    #[test]
    fn blocks_travel_in_few_runs() {
        assert_eq!(runs_of(&[], 4), []);
        assert_eq!(runs_of(&[7], 4), [(7, 1)]);
        assert_eq!(runs_of(&[3, 4, 5, 9, 20, 21], 4), [(3, 3), (9, 1), (20, 2)]);
        // The narrowest gap closes first.
        assert_eq!(runs_of(&[3, 4, 5, 9, 20, 21], 2), [(3, 7), (20, 2)]);
        assert_eq!(runs_of(&[3, 4, 5, 9, 20, 21], 1), [(3, 19)]);
    }

    #[test]
    fn only_blocks_up_to_the_last_token_count() {
        let table = [5, 6, 7, 8, 9, -1, -1, -1];
        let used: Vec<usize> = blocks_in_use(&table, 4, [33, 15].into_iter(), 16).collect();
        assert_eq!(used, [5, 6, 7, 9]);
        let all: Vec<usize> = blocks_in_use(&table, 4, [9_999, 16].into_iter(), 16).collect();
        assert_eq!(all, [5, 6, 7, 8, 9]);
    }

    #[test]
    fn available_memory_is_read_in_bytes() {
        let text = "MemTotal:       100 kB\nMemAvailable:    64 kB\n";
        assert_eq!(available_ram(text), Some(65_536));
        assert_eq!(available_ram("nothing"), None);
    }
}
