// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The passes of one pipeline stage in order, and what happens between them.

use std::ops::Range;

use anyhow::{Result, ensure};
use r80_plan::GlmLoopSpec;

/// One run of one layer. Layer numbers count from the stage's first layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Pass {
    pub(super) layer: usize,
    pub(super) cycle: usize,
    /// Searches the index and overwrites its list of picks first.
    pub(super) searches: bool,
    /// The list of picks it reads.
    pub(super) picks: usize,
    /// Belongs to the loop. Its later cycles also read their own last rows.
    pub(super) looped: bool,
    /// The first pass of a cycle: its input is what the cycle's gate mixes back in.
    pub(super) opens_cycle: bool,
    pub(super) closes_cycle: bool,
}

pub(super) struct Schedule {
    pub(super) passes: Vec<Pass>,
    pub(super) pick_lists: usize,
    /// Passes of the whole model that come before this stage.
    pub(super) passes_before: usize,
}

impl Pass {
    /// A later cycle of the loop: its own rows go to a ring, and it reads the last of them.
    pub(super) fn has_window(&self) -> bool {
        self.looped && self.cycle > 0
    }
}

impl Schedule {
    /// The passes over `layers`. Later cycles need the picks of the first one again, so every
    /// search in the loop has a list of its own; all others share the first list.
    pub(super) fn new(spec: &GlmLoopSpec, layers: Range<usize>) -> Result<Self> {
        let looped = spec.loop_range();
        let shares = |l: usize| layers.contains(&l);
        ensure!(
            looped.clone().all(shares) || !looped.clone().any(shares),
            "layers {layers:?} hold only a part of the loop {looped:?}"
        );
        let mut lists = vec![None; spec.num_layers()];
        let mut pick_lists = 1;
        for layer in layers.clone().filter(|&l| spec.searches[l]) {
            lists[layer] = Some(if looped.contains(&layer) {
                pick_lists += 1;
                pick_lists - 1
            } else {
                0
            });
        }
        let passes = spec
            .passes()
            .into_iter()
            .filter(|p| layers.contains(&p.layer))
            .map(|p| {
                let Some(picks) = lists[p.picks_from] else {
                    anyhow::bail!(
                        "layer {} reads the picks of layer {}, which is not on this stage",
                        p.layer,
                        p.picks_from
                    );
                };
                Ok(Pass {
                    layer: p.layer - layers.start,
                    cycle: p.cycle,
                    searches: p.searches(),
                    picks,
                    looped: looped.contains(&p.layer),
                    opens_cycle: p.layer == looped.start,
                    closes_cycle: p.layer + 1 == looped.end,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(!passes.is_empty(), "a stage without layers");
        let passes_before = spec
            .passes()
            .iter()
            .take_while(|p| p.layer < layers.start)
            .count();
        Ok(Self {
            passes,
            pick_lists,
            passes_before,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glm54() -> GlmLoopSpec {
        GlmLoopSpec {
            q_lora_rank: 2048,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            dense_layers: 3,
            prelude: 26,
            looped: 28,
            cycles: 2,
            window: 128,
            searches: (0..78).map(|l| l < 3 || (l - 2) % 4 == 0).collect(),
        }
    }

    #[test]
    fn two_stages_run_all_106_passes_and_the_loop_keeps_its_picks() -> Result<()> {
        let spec = glm54();
        let front = Schedule::new(&spec, 0..18)?;
        let back = Schedule::new(&spec, 18..78)?;
        assert_eq!(front.passes.len() + back.passes.len(), 106);
        assert_eq!((front.pick_lists, back.pick_lists), (1, 8));
        assert_eq!((front.passes_before, back.passes_before), (0, 18));

        let loops: Vec<&Pass> = back.passes.iter().filter(|p| p.looped).collect();
        assert_eq!(loops.len(), 56);
        for (first, second) in loops[..28].iter().zip(&loops[28..]) {
            assert_eq!((first.layer, first.picks), (second.layer, second.picks));
            assert!(first.picks > 0 && !second.searches);
        }
        assert!(loops[0].opens_cycle && loops[28].opens_cycle);
        assert!(loops[27].closes_cycle && loops[55].closes_cycle);
        assert_eq!(back.passes.iter().filter(|p| p.opens_cycle).count(), 2);
        // 18, 22, seven in the loop and 54, 58, ... 74.
        assert_eq!(back.passes.iter().filter(|p| p.searches).count(), 2 + 7 + 6);
        // The first layer of the coda searches again and may take the shared list.
        let coda = back.passes[8 + 56];
        assert_eq!((coda.layer, coda.picks, coda.searches), (54 - 18, 0, true));
        Ok(())
    }

    #[test]
    fn a_stage_cannot_cut_the_loop_or_lose_its_picks() {
        let spec = glm54();
        assert!(Schedule::new(&spec, 0..40).is_err());
        assert!(Schedule::new(&spec, 20..78).is_err());
        assert!(Schedule::new(&spec, 0..26).is_ok());
    }
}
