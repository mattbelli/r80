// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Which steps draw their words on the GPUs, without a CPU wait.

use r80_models::blocks::Draw;

use super::wire::PpStepWire;

/// Rounds of more sequences are drafted in pieces; their drafts stay the likeliest words.
const GPU_DRAW_SEQS: usize = 16;

/// The ranks compare 16 noisy words per row. At this top-p none of them is in the nucleus once
/// in 10^8 rows; far below it, that would change the odds.
const LOWEST_TOP_P: f32 = 0.7;

/// Every sequence is greedy or draws from the whole vocabulary or a large nucleus, and nothing
/// else needs the scores of the other ranks.
pub(super) fn gpus_draw(step: &PpStepWire) -> bool {
    !step.has_penalties_bias_or_mask()
        && !step.requests_logprobs()
        && (0..step.input.num_seqs.max(0) as usize).all(|s| {
            step.temperatures.get(s).copied().unwrap_or(0.0) <= 0.0
                || (step.top_ps.get(s).copied().unwrap_or(1.0) >= LOWEST_TOP_P
                    && step.top_ks.get(s).copied().unwrap_or(-1) <= 0
                    && step.min_ps.get(s).copied().unwrap_or(0.0) <= 0.0)
        })
}

/// How each sequence draws, for drafter and verify rows. Any other kind of sampling compares
/// each draft with an unrelated draw, where the likeliest word is the best draft.
pub(super) fn gpu_draws(step: &PpStepWire) -> Vec<Draw> {
    if step.seeds.len() > GPU_DRAW_SEQS {
        return Vec::new();
    }
    let here = gpus_draw(step);
    let draw = |(s, &seed)| match step.temperatures.get(s) {
        Some(&temperature) if here && temperature > 0.0 => Draw {
            temperature,
            top_p: step.top_ps.get(s).copied().unwrap_or(1.0),
            seed,
        },
        _ => Draw::default(),
    };
    step.seeds.iter().enumerate().map(draw).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pp_worker::stage_step_pack::tests::dummy_step_for_pack;

    fn step(temperatures: Vec<f32>, top_ps: Vec<f32>, top_ks: Vec<i32>) -> PpStepWire {
        let mut step = dummy_step_for_pack(temperatures.len());
        (step.temperatures, step.top_ps, step.top_ks) = (temperatures, top_ps, top_ks);
        step
    }

    #[test]
    fn greedy_rows_the_whole_vocabulary_and_large_nuclei_are_drawn_on_the_gpus() {
        assert!(gpus_draw(&step(vec![1.0], vec![1.0], vec![-1])));
        let mixed = step(vec![0.0, 0.7], vec![0.5, 1.0], vec![1, 0]);
        assert!(gpus_draw(&mixed));
        let drawn = |temperature, top_p, seed| Draw {
            temperature,
            top_p,
            seed,
        };
        let want = [Draw::default(), drawn(0.7, 1.0, mixed.seeds[1])];
        assert_eq!(gpu_draws(&mixed), want);
        let nucleus = step(vec![1.0], vec![0.95], vec![-1]);
        assert_eq!(gpu_draws(&nucleus), [drawn(1.0, 0.95, nucleus.seeds[0])]);
        let small = step(vec![1.0], vec![0.5], vec![-1]);
        assert_eq!(gpu_draws(&small), [Draw::default()]);
        assert!(!gpus_draw(&step(vec![1.0], vec![1.0], vec![64])));
        let mut other = step(vec![1.0], vec![1.0], vec![-1]);
        other.min_ps = vec![0.01];
        assert!(!gpus_draw(&other));
        other.min_ps = vec![0.0];
        other.want_logprobs = vec![true];
        assert!(!gpus_draw(&other));
        other.want_logprobs = vec![false];
        other.presence_penalties = vec![0.5];
        assert!(!gpus_draw(&other));
    }
}
