// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Restart points at the end of answers.
//
// The next turn of a conversation repeats the prompt and the answer, and goes on from there. It can start only where the
// state of the model was kept. For the end of a prompt that happens while it is read (`prefix::maybe_plan_gdn_save`). No
// step stops at the end of an answer, and there is no telling where that will be, so without a point of its own the next
// turn reads the whole answer again.
//
// Some models still have what belongs to a state when later steps went on from there
// (`r80_models::PpStageRunner::keeps_points`). For these the last whole block of every answer becomes a restart point
// here, once the answer is over.

use r80_kv::HiCacheEvictOp;

use super::ContinuousScheduler;
use super::vision_prefix::{block_hashes, commit_kv_prefix};

/// An answer with fewer whole blocks is read again: the few milliseconds are not worth a slot.
const FEWEST_BLOCKS: usize = 4;

/// A state that the cards are to keep, though later steps went on from there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PointToKeep {
    /// The slot that the sequence had until now.
    pub(crate) slot: i32,
    /// The slot for the state behind the first `end` words.
    pub(crate) kept: i32,
    pub(crate) end: usize,
    /// Where the blocks of the sequence belong, up to that word.
    pub(crate) blocks: Vec<i32>,
    /// What has to go to CPU RAM first, the content of these blocks and of that slot until now included. A point that
    /// comes later may displace this one, and then its own list has it.
    pub(crate) out: Vec<HiCacheEvictOp>,
}

impl ContinuousScheduler {
    /// Keeps the end of answers from now on. Whoever drives the cards then lets them keep what
    /// [`Self::take_points_to_keep`] says after every step.
    pub(crate) fn with_kept_answers(mut self) -> Self {
        self.points_to_keep = self.hybrid_cache.is_some().then(Vec::new);
        self
    }

    /// The new points. The cards have to keep them one after the other, before anything else happens to a slot or a
    /// block.
    pub(crate) fn take_points_to_keep(&mut self) -> Vec<PointToKeep> {
        let points = self.points_to_keep.as_mut();
        points.map_or_else(Vec::new, std::mem::take)
    }

    /// Ends sequences whose last step is done, and makes the ends of their answers restart points where that is worth it
    /// and there is room.
    pub(super) fn end_answers(&mut self, finished_ids: &[u64]) {
        for &id in finished_ids {
            if self.points_to_keep.is_some()
                && let Some(at) = self.running.iter().position(|s| s.req.id == id)
                && let Some(point) = self.end_of_answer(at)
                && let Some(points) = &mut self.points_to_keep
            {
                points.push(point);
            }
        }
        self.free_finished_seqs(finished_ids);
    }

    fn end_of_answer(&mut self, at: usize) -> Option<PointToKeep> {
        let size = self.kv_pool.block_size();
        let seq = self.running.get(at)?;
        if size == 0 || seq.is_prefilling() || seq.gdn_slot < 0 {
            return None;
        }
        // Nobody has read the last word yet.
        let blocks = (seq.all_tokens.len().max(1) - 1) / size;
        let of_prompt = (seq.req.prompt_tokens.len().max(1) - 1) / size;
        if blocks < of_prompt + FEWEST_BLOCKS {
            return None;
        }
        let (id, slot, end) = (seq.req.id, seq.gdn_slot, blocks * size);
        let words = seq.all_tokens.get(..end)?;
        let images = &seq.req.vision_images;
        let hashes = block_hashes(words, images, seq.req.lora_hash(), size);
        let hash = *hashes.as_slice().last()?;
        let of_prompt_end = of_prompt.checked_sub(1);
        let prompt = of_prompt_end.and_then(|last| hashes.as_slice().get(last).copied());

        let cache = self.hybrid_cache.as_mut()?;
        if cache.contains(hash) {
            cache.touch(hash);
            return None;
        }
        // The last round may have confirmed more words than the sequence has blocks for.
        self.ensure_kv_slots(id, end - 1, 1).ok()?;
        let table = self.kv_pool.block_table(id)?.get(..blocks)?.to_vec();
        let rebuild = end - of_prompt * size;
        let kept = self.hybrid_cache.as_mut()?.alloc_answer_slot(rebuild)?;
        self.sync_state_unit_evictions(true);

        let seq = self.running.get(at)?;
        let images = &seq.req.vision_images;
        commit_kv_prefix(&mut self.kv_pool, id, &seq.all_tokens, end, images);
        let resident = self.kv_pool.contains_prefix_hash(hash);
        let cache = self.hybrid_cache.as_mut()?;
        if !resident {
            cache.recycle_gdn_slot(kept);
            return None;
        }
        cache.insert_answer(hash, end, kept, rebuild, prompt);
        self.kv_pool.attach_state_anchor(hash);
        self.sync_state_unit_evictions(true);
        Some(PointToKeep {
            slot,
            kept,
            end,
            blocks: table,
            out: self.take_hicache_evict_ops(),
        })
    }
}
