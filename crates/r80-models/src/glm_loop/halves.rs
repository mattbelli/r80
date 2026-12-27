// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 prompt chunks in two halves of their rows, for cards whose sums cross PCIe.
//
// The two halves take turns, block by block. While one computes, a second stream sums the last block of the other
// over the cards, adds it to the residual stream and norms that for the next block. The first half is always a block
// ahead, so the second finds its rows in the context. Where the cards share the index search, both halves search
// before the first one reads, so the exchange of the picks has time as well.
//
// The experts read all their weights once for each half. In a step of a few hundred rows that takes longer than the
// sums they would hide, so there they take all rows at once.

use crate::GraphCaptureDims;

use super::forward::Step;
use super::tiers::CACHED_TOKENS;

/// Steps of up to this many rows run in one piece. They read rows from CPU RAM through the cache on the card, where two
/// halves would push out each other's rows.
pub(super) const WHOLE_ROWS: usize = CACHED_TOKENS;

/// Steps in halves of up to this many rows give them to the experts all at once. On three A100s this is 10 ms faster at
/// 368 rows, the same at 496, and 43 ms slower at 992.
pub(super) const EXPERT_ROWS: usize = 512;

/// Rows of the first half, a multiple of 64 so that no tile of a kernel holds rows of both.
fn first_half(rows: usize) -> usize {
    (rows / 2 + 32) / 64 * 64
}

/// The most rows that run in one piece in steps of up to `max_step` rows.
pub(super) fn piece_rows(in_halves: bool, max_step: usize) -> usize {
    if in_halves {
        let first = first_half(max_step);
        first.max(max_step - first).max(WHOLE_ROWS).min(max_step)
    } else {
        max_step
    }
}

impl<'a> Step<'a> {
    pub(super) fn rows(&self) -> usize {
        usize::try_from(self.dims.num_tokens).unwrap_or(0)
    }

    /// The rows of the step in two halves.
    pub(super) fn halves(&self) -> [Step<'a>; 2] {
        let split = first_half(self.rows());
        [(0, 0, split), (1, split, self.rows() - split)].map(|(half, first, rows)| Step {
            dims: GraphCaptureDims {
                num_tokens: rows as i32,
                ..self.dims
            },
            first: self.first + first,
            half,
            ..*self
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_fit_a_piece_and_cover_the_step() {
        assert_eq!(piece_rows(false, 2048), 2048);
        assert_eq!(piece_rows(true, 2048), 1024);
        assert_eq!(piece_rows(true, 4096), 2048);
        // A small step limit leaves nothing to split.
        assert_eq!((piece_rows(true, 256), piece_rows(true, 600)), (256, 320));
        for max_step in [600, 1983, 2000, 2048, 4096] {
            let room = piece_rows(true, max_step);
            for rows in WHOLE_ROWS + 1..=max_step {
                let split = first_half(rows);
                assert!(split.is_multiple_of(64) && split < rows, "{rows}");
                for half in [split, rows - split] {
                    assert!((1..=room).contains(&half), "{half} of {rows}");
                }
            }
        }
    }
}
