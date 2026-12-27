// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — How the free memory of a card becomes GLM-5.4 context, and where rows lie in a bank.

use super::buffers::pick_rows;
use super::tiers::{CACHED_TOKENS, TierPlan};

/// Values in a context row: 512 latent ones, key and value in one, and the rotary key.
pub(super) const ROW: usize = 576;
/// Bytes of a row: latent values in 4 bits, rotary ones in 8, two FP32 scales.
pub(super) const LATENT: usize = 256;
pub(super) const ROTARY: usize = 64;
pub(super) const SCALES: usize = 8;
pub(super) const ROW_ARRAYS: [usize; 3] = [LATENT, ROTARY, SCALES];
pub(super) const ROW_BYTES: usize = LATENT + ROTARY + SCALES;
/// The first positions of a sequence are kept in 8 bits. One of them takes most of the attention
/// of every head, so its error is the error of the result.
pub(super) const EXACT: usize = 64;
/// And so are the last rows before the token that reads. Layers inside the loop read these most.
pub(super) const RECENT: usize = 128;
const SNAPSHOTS_MAX: usize = 2048;
/// One part in this many of the free memory goes to slots kept for later requests, or as many
/// slots as are wanted if they take no more than the larger share.
const SNAPSHOT_SHARE: usize = 16;
const SNAPSHOT_SHARE_MAX: usize = 8;
const SNAPSHOTS_WANTED: usize = 32;
/// A round writes the rows of its drafts, and a shorter one after it may start in front of their end. So the last row in
/// a ring may be this much further than the last step says.
const REFUSED_ROWS: usize = 32;
/// Runs of rows that a copy of a slot has at most: the fine halves of the first positions, those of
/// the last ones and the window of the loop. The last two wrap around in both their rings.
pub(super) const RUNS_PER_SLOT: usize = 1 + 2 * 3;

/// Sizes of the banks, known before the free memory is.
#[derive(Debug, Clone, Copy)]
pub(super) struct CacheShape {
    pub(super) layers: usize,
    pub(super) index_layers: usize,
    pub(super) index_dim: usize,
    /// Layers of the loop on this stage: each has a window in every slot.
    pub(super) looped: usize,
    pub(super) window: usize,
    pub(super) block_size: usize,
    pub(super) max_batch: usize,
    /// Tokens one step may add to a sequence.
    pub(super) max_step: usize,
    /// What a drafter keeps per slot, active or not.
    pub(super) drafter_slot: usize,
    /// Searches in the loop, whose picks its later cycles need again, and the picks of one token.
    pub(super) kept_searches: usize,
    pub(super) picks: usize,
}

/// How much context is wanted.
#[derive(Debug, Clone, Copy)]
pub(super) struct Wanted {
    /// Blocks of the longest sequence. CPU RAM takes what the card has no room for.
    pub(super) least: usize,
    /// Blocks that all sequences together can use.
    pub(super) most: usize,
    /// Blocks whose rows may be on the card.
    pub(super) most_on_card: usize,
    /// The unit in which CPU RAM goes into a bank, if the driver can do that.
    pub(super) ram_granule: Option<usize>,
}

/// What fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Fit {
    /// Slots kept for later requests.
    pub(super) snapshots: usize,
    /// Blocks of context, and those of them whose rows are on the card.
    pub(super) blocks: usize,
    pub(super) on_card: usize,
}

impl Fit {
    /// What fits on both of two cards.
    pub(super) fn least(self, other: Self) -> Self {
        Self {
            snapshots: self.snapshots.min(other.snapshots),
            blocks: self.blocks.min(other.blocks),
            on_card: self.on_card.min(other.on_card),
        }
    }
}

/// Where the parts of a bank begin, in rows: the fine halves of active slots and of kept ones, then
/// the rings of the loop and the copies of their ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RowPlan {
    pub(super) fine: usize,
    pub(super) kept_fine: usize,
    pub(super) ring: usize,
    pub(super) kept: usize,
    pub(super) end: usize,
}

/// A ring that every active slot has, and the copy of its last `window` positions in a kept slot.
#[derive(Debug, Clone, Copy)]
struct Ring {
    /// The rows of a position, next to each other.
    width: usize,
    window: usize,
    /// Positions that go around, first row of the first slot, rows from slot to slot.
    active: (usize, usize, usize),
    kept: (usize, usize, usize),
}

impl CacheShape {
    pub(super) fn bytes_per_block(&self) -> usize {
        self.block_size * (self.layers * ROW_BYTES + self.index_layers * (self.index_dim + SCALES))
    }

    /// A step reads the window of its first token after it wrote its last one.
    pub(super) fn ring_len(&self) -> usize {
        (self.max_step + self.window).next_multiple_of(16)
    }

    /// The same for the fine halves of the last positions in the pages.
    pub(super) fn fine_ring_len(&self) -> usize {
        (self.max_step + RECENT).next_multiple_of(16)
    }

    /// How far the last step may have gone beyond a state that can still be kept: every row further takes one from the
    /// other end of the rings.
    pub(super) fn rows_to_spare(&self) -> usize {
        self.max_step.saturating_sub(REFUSED_ROWS)
    }

    /// Active slots and the one for padded rows.
    pub(super) fn slots(&self) -> usize {
        self.max_batch + 1
    }

    /// What a slot takes beside its pages, with rings of `recent` fine halves and `window` pairs.
    fn slot_bytes(&self, recent: usize, window: usize) -> usize {
        let rows = self.layers * (EXACT + recent) + self.looped * 2 * window;
        rows * ROW_BYTES + self.drafter_slot
    }

    fn active_bytes(&self) -> usize {
        self.slots() * self.slot_bytes(self.fine_ring_len(), self.ring_len())
    }

    pub(super) fn snapshot_bytes(&self) -> usize {
        self.slot_bytes(RECENT, self.window)
    }

    /// Shares `free` bytes of the card between slots kept for later requests and blocks of context.
    pub(super) fn fit(&self, free: usize, keep_slots: bool, wanted: Wanted) -> Fit {
        let (room, each) = (
            free.saturating_sub(self.active_bytes()),
            self.snapshot_bytes(),
        );
        let snapshots = if keep_slots {
            (room / SNAPSHOT_SHARE / each)
                .max(SNAPSHOTS_WANTED.min(room / SNAPSHOT_SHARE_MAX / each))
                .min(SNAPSHOTS_MAX)
        } else {
            0
        };
        // One block more takes the writes of padded rows.
        let blocks = (room - snapshots * each) / self.bytes_per_block();
        let blocks = blocks.saturating_sub(1).min(wanted.most);
        let on_card = Fit {
            snapshots,
            blocks,
            on_card: blocks,
        };
        let total = wanted.least.max(blocks).min(wanted.most);
        let few = blocks.min(wanted.most_on_card) < total;
        let Some(granule) = wanted.ram_granule.filter(|_| few) else {
            return on_card;
        };
        let fits = |on_card: usize| {
            let fit = Fit {
                snapshots,
                blocks: total,
                on_card,
            };
            self.bytes_with_ram(&fit, granule) <= free
        };
        if !fits(1) {
            return on_card;
        }
        let (mut low, mut high) = (1, total.min(wanted.most_on_card.saturating_add(1)));
        while high - low > 1 {
            let middle = low.midpoint(high);
            if fits(middle) {
                low = middle;
            } else {
                high = middle;
            }
        }
        Fit {
            snapshots,
            blocks: total,
            on_card: low,
        }
    }

    /// Card memory for context when some of its rows are in CPU RAM.
    fn bytes_with_ram(&self, fit: &Fit, granule: usize) -> usize {
        let plan = self.rows(fit.on_card, fit.snapshots);
        let bank = |rows| TierPlan::bank_bytes(granule, rows);
        let blocks = fit.blocks + 1;
        let keys = self.index_layers * (self.index_dim + SCALES);
        self.looped * bank(plan.end)
            + (self.layers - self.looped) * bank(plan.ring)
            + blocks * self.block_size * keys
            + TierPlan::pool_bytes(granule, (blocks - fit.on_card) * self.block_size)
            + self.kept_searches * self.kept_picks_bytes()
            + (self.slots() + fit.snapshots) * self.drafter_slot
    }

    /// The picks of one search, for the longest step that makes its lists anew in later cycles.
    pub(super) fn kept_picks_bytes(&self) -> usize {
        pick_rows(CACHED_TOKENS) * self.picks * 4
    }

    /// `pages`: blocks whose rows are on the card.
    pub(super) fn rows(&self, pages: usize, snapshots: usize) -> RowPlan {
        let fine = pages * self.block_size;
        let kept_fine = fine + self.slots() * (EXACT + self.fine_ring_len());
        let ring = kept_fine + snapshots * (EXACT + RECENT);
        let kept = ring + self.slots() * self.ring_len() * 2;
        RowPlan {
            fine,
            kept_fine,
            ring,
            kept,
            end: kept + snapshots * self.window * 2,
        }
    }

    /// Whose rows a slot number stands for: those of an active slot or of a kept one.
    pub(super) fn place(&self, slot: i32, snapshots: usize) -> Option<Place> {
        let slot = usize::try_from(slot).ok()?;
        match slot.checked_sub(self.slots()) {
            None => Some(Place::Active(slot)),
            Some(kept) if kept < snapshots => Some(Place::Kept(kept)),
            Some(_) => None,
        }
    }

    /// The runs of rows that bring the fine halves of a sequence of `end` tokens to another slot.
    pub(super) fn fine_runs(&self, plan: &RowPlan, places: (Place, Place), end: usize) -> Vec<Run> {
        let recent = self.fine_ring_len();
        let (active, kept) = (EXACT + recent, EXACT + RECENT);
        let first = |place: Place| match place {
            Place::Active(slot) => plan.fine + slot * active,
            Place::Kept(slot) => plan.kept_fine + slot * kept,
        };
        let ring = Ring {
            width: 1,
            window: RECENT,
            active: (recent, plan.fine + EXACT, active),
            kept: (RECENT, plan.kept_fine + EXACT, kept),
        };
        let start = Run::new(first(places.0), first(places.1), end.min(EXACT));
        let mut runs = vec![start];
        runs.extend(ring.runs(places, EXACT, end));
        runs
    }

    /// The runs that bring the last rows of the loop's window to another ring.
    pub(super) fn window_runs(
        &self,
        plan: &RowPlan,
        places: (Place, Place),
        end: usize,
    ) -> Vec<Run> {
        let (len, window) = (self.ring_len(), self.window);
        let ring = Ring {
            width: 2,
            window,
            active: (len, plan.ring, 2 * len),
            kept: (window, plan.kept, 2 * window),
        };
        ring.runs(places, 0, end)
    }
}

impl Ring {
    /// The runs that bring the window before `end` to another slot. It begins at `least` or later.
    fn runs(&self, (from, to): (Place, Place), least: usize, end: usize) -> Vec<Run> {
        // The row of a position, and how many go on from there before the ring starts again.
        let place = |place: Place, at: usize| {
            let ((len, first, stride), slot) = match place {
                Place::Active(slot) => (self.active, slot),
                Place::Kept(slot) => (self.kept, slot),
            };
            (
                first + slot * stride + self.width * (at % len),
                len - at % len,
            )
        };
        let (mut runs, mut at) = (Vec::new(), end.saturating_sub(self.window).max(least));
        while at < end {
            let ((source, left), (target, room)) = (place(from, at), place(to, at));
            let positions = (end - at).min(left).min(room);
            runs.push(Run::new(source, target, self.width * positions));
            at += positions;
        }
        runs
    }
}

/// Rows of a slot live with the active ones or among the kept ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Place {
    Active(usize),
    Kept(usize),
}

/// Rows next to each other that go from one place of a bank to another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Run {
    pub(super) source: usize,
    pub(super) target: usize,
    pub(super) rows: usize,
}

impl Run {
    fn new(source: usize, target: usize, rows: usize) -> Self {
        Self {
            source,
            target,
            rows,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: usize = 1_000_000_000;

    fn a100() -> CacheShape {
        CacheShape {
            layers: 60,
            index_layers: 15,
            index_dim: 128,
            looped: 28,
            window: 128,
            block_size: 16,
            max_batch: 8,
            max_step: 2048,
            drafter_slot: 0,
            kept_searches: 7,
            picks: 2048,
        }
    }

    const NO_RAM: Wanted = Wanted {
        least: 32_769,
        most: 1_000_000,
        most_on_card: usize::MAX,
        ram_granule: None,
    };

    fn used(shape: &CacheShape, fit: &Fit) -> usize {
        shape.active_bytes()
            + fit.snapshots * shape.snapshot_bytes()
            + (fit.blocks + 1) * shape.bytes_per_block()
    }

    #[test]
    fn a_drafter_leaves_room_for_the_kept_slots_wanted() {
        // 129 blocks of 16 rows, 5 layers, 4 heads of 64 on this card, keys and values in FP16.
        let shape = CacheShape {
            drafter_slot: 129 * 16 * 5 * 4 * 64 * 2 * 2,
            ..a100()
        };
        assert_eq!(shape.snapshot_bytes(), 6_129_664 + 10_567_680);
        let fit = shape.fit(8 * GB, true, NO_RAM);
        assert_eq!(fit.snapshots, SNAPSHOTS_WANTED);
        assert!(
            fit.blocks * 16 > 300_000 && fit.on_card == fit.blocks,
            "{fit:?}"
        );
        assert!(used(&shape, &fit) <= 8 * GB);
        // Little memory: context first, an eighth at most for kept slots.
        assert!(shape.fit(2 * GB, true, NO_RAM).snapshots < 20);
    }

    #[test]
    fn memory_goes_to_context_first() {
        let shape = a100();
        // 328 B per layer and 136 B per search.
        assert_eq!(shape.bytes_per_block(), 16 * (60 * 328 + 15 * 136));
        assert_eq!((shape.ring_len(), shape.fine_ring_len()), (2176, 2176));
        assert_eq!(shape.snapshot_bytes(), (60 * 192 + 28 * 256) * 328);
        let fit = shape.fit(20 * GB, true, NO_RAM);
        assert!(fit.snapshots > 150 && fit.blocks * 16 > 800_000, "{fit:?}");
        assert!(used(&shape, &fit) <= 20 * GB && used(&shape, &fit) > 19 * GB);
        assert_eq!(shape.fit(4 * GB, false, NO_RAM).snapshots, 0);
        assert_eq!(shape.fit(0, true, NO_RAM).blocks, 0);
        let few = Wanted {
            most: 500,
            ..NO_RAM
        };
        assert_eq!(shape.fit(20 * GB, true, few).blocks, 500);
    }

    #[test]
    fn rows_without_room_go_to_ram() {
        let shape = a100();
        let with_ram = Wanted {
            ram_granule: Some(2 << 20),
            ..NO_RAM
        };
        // Room for all: nothing changes.
        let large = shape.fit(20 * GB, true, with_ram);
        assert_eq!(large, shape.fit(20 * GB, true, NO_RAM));
        // Room for 300K tokens, 524K are wanted.
        let plain = shape.fit(8 * GB, true, NO_RAM);
        let fit = shape.fit(8 * GB, true, with_ram);
        assert_eq!((fit.blocks, fit.snapshots), (32_769, plain.snapshots));
        assert!(
            plain.blocks * 16 > 280_000 && fit.on_card * 16 > 240_000,
            "{plain:?} {fit:?}"
        );
        assert!(fit.on_card < plain.blocks);
        let bytes = shape.bytes_with_ram(&fit, 2 << 20);
        assert!(bytes <= 8 * GB && bytes > 7 * GB, "{bytes}");
        // Whoever wants a part of the card for something else still gets as much context.
        let limited = Wanted {
            most_on_card: 5_000,
            ..with_ram
        };
        let less = shape.fit(20 * GB, true, limited);
        assert_eq!((less.on_card, less.blocks), (5_000, large.blocks));
        assert_eq!(shape.fit(8 * GB, true, limited).blocks, fit.blocks);
        // The keys alone need more than this.
        let small = shape.fit(GB, true, with_ram);
        assert_eq!(small, shape.fit(GB, true, NO_RAM));
    }

    #[test]
    fn a_stage_without_loop_keeps_slots_too() {
        let shape = CacheShape {
            layers: 18,
            index_layers: 6,
            looped: 0,
            ..a100()
        };
        assert_eq!(shape.snapshot_bytes(), 18 * 192 * 328);
        assert!(shape.fit(4 * GB, true, NO_RAM).snapshots >= 64);
    }

    /// Every position of a slot moves once, to the row of the same position.
    #[test]
    fn runs_bring_a_slot_to_its_new_place() {
        let shape = CacheShape {
            max_step: 256,
            ..a100()
        };
        let plan = shape.rows(101, 3);
        assert_eq!(plan.fine, 101 * 16);
        assert_eq!(plan.kept_fine, plan.fine + 9 * (64 + 384));
        assert_eq!(plan.ring, plan.kept_fine + 3 * 192);
        assert_eq!(plan.end, plan.kept + 3 * 256);
        let (from, to) = (Place::Active(4), Place::Kept(2));
        for end in [0, 1, 64, 100, 128, 190, 383, 385, 500, 90_001] {
            for places in [(from, to), (to, from)] {
                let row = |place, at: usize| match (place, at < 64) {
                    (Place::Active(slot), true) => plan.fine + slot * 448 + at,
                    (Place::Active(slot), false) => plan.fine + slot * 448 + 64 + at % 384,
                    (Place::Kept(slot), true) => plan.kept_fine + slot * 192 + at,
                    (Place::Kept(slot), false) => plan.kept_fine + slot * 192 + 64 + at % 128,
                };
                let runs = shape.fine_runs(&plan, places, end);
                assert!(runs.len() <= 4 && runs[1..].iter().all(|r| r.rows > 0));
                let moved = runs
                    .iter()
                    .flat_map(|r| (0..r.rows).map(|i| (r.source + i, r.target + i)));
                let positions = (0..end.min(64)).chain(end.saturating_sub(128).max(64)..end);
                let wanted = positions.map(|at| (row(places.0, at), row(places.1, at)));
                assert!(moved.eq(wanted), "{end}");

                let runs = shape.window_runs(&plan, places, end);
                assert!(runs.len() <= 3 && runs.iter().all(|r| r.rows <= 256));
                let mut at = end.saturating_sub(128);
                for run in runs {
                    let row = |place, at: usize| match place {
                        Place::Active(slot) => plan.ring + 2 * (slot * 384 + at % 384),
                        Place::Kept(slot) => plan.kept + 2 * (slot * 128 + at % 128),
                    };
                    for pair in 0..run.rows / 2 {
                        assert_eq!(run.source + 2 * pair, row(places.0, at));
                        assert_eq!(run.target + 2 * pair, row(places.1, at));
                        at += 1;
                    }
                }
                assert_eq!(at, end);
            }
        }
        assert_eq!(shape.place(8, 3), Some(Place::Active(8)));
        assert_eq!(shape.place(11, 3), Some(Place::Kept(2)));
        assert_eq!((shape.place(12, 3), shape.place(-1, 3)), (None, None));
    }
}
