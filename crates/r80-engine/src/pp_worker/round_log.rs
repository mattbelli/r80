// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — A line in the log for everything that the coordinator sends and gets back, to find out which round
// brought a wrong word. Off unless `RUST_LOG=info,rounds=debug` asks for it, as it has the words of all texts.

use tracing::{Level, debug, enabled};

use super::wire::PpWireFrame;

/// The most words and blocks of a sequence that a line shows.
const SHOWN: usize = 40;

fn on() -> bool {
    enabled!(target: "rounds", Level::DEBUG)
}

/// The step in `frame`, sequence by sequence: words from `position` on, and the blocks from a few before it on.
pub(super) fn sent(frame: &PpWireFrame, block_size: usize) {
    if !on() {
        return;
    }
    let input = &frame.step.input;
    let count = |n: i32| usize::try_from(n).unwrap_or(0);
    let stride = count(input.max_blocks_per_seq);
    if !frame.kv_copy_src.is_empty() {
        let (from, to) = (&frame.kv_copy_src, &frame.kv_copy_dst);
        debug!(target: "rounds", batch = frame.micro_batch_id, ?from, ?to, "blocks copied first");
    }
    let bounds = input.query_start_loc.windows(2);
    for (place, (slot, bounds)) in input.state_slots.iter().zip(bounds).enumerate() {
        let (from, to) = (count(bounds[0]), count(bounds[1]));
        let words = input.token_ids.get(from..to).unwrap_or_default();
        let position = input.positions.get(from).copied().unwrap_or(-1);
        let row = place * stride..(place + 1) * stride;
        let row = input.block_table.get(row).unwrap_or_default();
        let first_block = (count(position) / block_size.max(1)).saturating_sub(3);
        let blocks: Vec<i32> = row.iter().skip(first_block).take(SHOWN).copied().collect();
        debug!(
            target: "rounds",
            mode = frame.mode,
            batch = frame.micro_batch_id,
            shape = ?frame.step.graph_bucket,
            on_guess = frame.ahead.counts_on_last,
            slot,
            position,
            rows = words.len(),
            words = ?&words[..words.len().min(SHOWN)],
            first_block,
            ?blocks,
            "sent"
        );
    }
}

/// The answer to a round: `counts` words per sequence, one sequence after the other in `words`.
pub(super) fn answered(batch: u32, counts: &[i32], words: &[i32]) {
    if on() {
        debug!(target: "rounds", batch, ?counts, ?words, "answered");
    }
}
