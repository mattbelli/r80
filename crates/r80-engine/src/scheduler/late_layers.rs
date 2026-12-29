// SPDX-License-Identifier: Apache-2.0
// r80 — Prompt chunks that stop before the late layers of a model (`r80_models::LateLayers`).
//
// Late layers keep only a window, so a chunk far in front of the next boundary does without them. Two kinds of
// boundaries need all layers: the end of the prompt, and restart points that a short question may follow, i.e. the last
// one of a prompt and those where conversations part. The periodic restart points inside a long prompt are kept with
// unfinished late layers instead of slowing the prompt down. Such a point serves every prompt that still has enough to
// read behind it. `unfinished` says from which token on; other prompts start from an earlier point.

use std::collections::HashMap;

use r80_models::LateLayers;

use super::{ActiveSequence, ContinuousScheduler};

#[derive(Default)]
pub(super) struct LateState {
    /// None: every chunk goes through all layers.
    layers: Option<LateLayers>,
    /// Restart points whose late layers were not finished, by block hash, with the first boundary at which a prompt
    /// that goes on from there is exact again. Entries stay for good: a snapshot in CPU RAM may outlive any copy on the
    /// cards, and RAM never takes a second copy of the same text. One entry stands for thousands of tokens read.
    unfinished: HashMap<u64, usize>,
}

/// The next boundary at or behind `from` that needs all layers.
fn next_boundary(seq: &ActiveSequence, from: usize) -> usize {
    let targets = seq.checkpoint_targets.iter().copied();
    targets
        .filter(|t| *t >= from && seq.periodic_checkpoints.binary_search(t).is_err())
        .min()
        .unwrap_or(seq.req.prompt_tokens.len())
}

impl ContinuousScheduler {
    /// Lets prompt chunks stop before `layers` from now on. Whoever drives the cards has to follow
    /// [`super::ScheduledStep::prompt_stop`].
    pub fn with_late_layers(mut self, layers: Option<LateLayers>) -> Self {
        self.late.layers = layers;
        self
    }

    /// Cuts a chunk of `chunk` tokens so that the one that ends at the boundary is a full one. The number of chunks
    /// stays the same, but the one before can stop earlier.
    pub(super) fn fill_last_chunk(&self, seq: &ActiveSequence, chunk: usize) -> usize {
        let start = seq.prompt_processed;
        let left = next_boundary(seq, start + 1).saturating_sub(start);
        if self.late.layers.is_some() && left > chunk && left < 2 * chunk {
            left - chunk
        } else {
            chunk
        }
    }

    /// The layer before which a step can stop once the chunk of sequence `idx` that ends at `end` is part of it, if any:
    /// the step goes as far as the sequence that needs the most layers. `others` is that layer for the sequences before
    /// it. The sequence remembers from where on it is exact again.
    pub(super) fn stop_chunk(
        &mut self,
        idx: usize,
        end: usize,
        others: Option<usize>,
    ) -> Option<usize> {
        let layers = self.late.layers?;
        let seq = &mut self.running[idx];
        let stop = layers.stop(next_boundary(seq, end) - end)?;
        seq.late_exact_from = seq.late_exact_from.max(end + layers.reach(stop));
        others.map(|others| others.max(stop))
    }

    /// Notes that the restart point `hash` is kept before its late layers are exact.
    pub(super) fn note_unfinished(&mut self, hash: u64, exact_from: usize) {
        let entry = self.late.unfinished.entry(hash).or_default();
        *entry = exact_from.max(*entry);
    }

    /// The first boundary at which a sequence that goes on from the restart point `hash` is exact.
    pub(super) fn late_exact_from(&self, hash: Option<u64>) -> usize {
        let from = hash.and_then(|hash| self.late.unfinished.get(&hash));
        from.copied().unwrap_or(0)
    }

    /// Whether a prompt of `prompt_len` tokens can go on from the restart point `hash`: everything has to be exact at
    /// the last restart point of the prompt, right in front of its end.
    pub(super) fn can_start_from(&self, hash: u64, prompt_len: usize) -> bool {
        let block = self.kv_pool.block_size().max(1);
        self.late_exact_from(Some(hash)) <= prompt_len.saturating_sub(1) / block * block
    }

    /// The blocks of `resident` up to the last restart point that a prompt of `prompt_len` tokens can use.
    pub(super) fn startable<'a>(&self, resident: &'a [u64], prompt_len: usize) -> &'a [u64] {
        if self.late.unfinished.is_empty() {
            return resident;
        }
        &resident[..self.peek_matched_prefix_blocks(resident, prompt_len)]
    }
}

#[cfg(test)]
#[path = "late_layers_tests.rs"]
pub(super) mod tests;
