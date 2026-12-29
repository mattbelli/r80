// SPDX-License-Identifier: Apache-2.0
// r80 — Prompt chunks without late layers, against the model of the cards in `host_tier_tests`. It follows which rows of
// the late layers are exact, and stops the test when a word or a drafter would read one that is not.

use std::ops::Range;

use r80_kv::{PagedKvPool, SparseCheckpointPolicy};
use r80_models::LateLayers;
use tokio::sync::mpsc;

use super::super::host_tier_tests::{Dice, Lab, SIZE, Seen, branching_conversations, tokenizer};
use super::super::{
    ContinuousScheduler, DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, ScheduledStep, ScheduledWork,
};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};

/// A chunk of these tests has 128 tokens, and there is a periodic restart point every 256.
const LATE: LateLayers = LateLayers {
    first: 2,
    end: 6,
    window: 48,
    kept: 64,
};

/// For each late layer the first row from which on its input was exact and it ran (0: all of them).
pub(in super::super) type LateFrom = [usize; 4];

/// Runs the late layers for `rows` of a sequence and follows which rows are exact. Whatever leaves the last one has to
/// be, and so does what a drafter reads.
pub(in super::super) fn run_late_layers(
    late: LateLayers,
    state: &mut LateFrom,
    seen: &mut Seen,
    rows: Range<usize>,
    step: &ScheduledStep,
    output: bool,
) {
    let decode = step.input.is_pure_decode;
    let stop = step.prompt_stop.unwrap_or(late.end);
    assert!(stop == late.end || !(decode || output));
    let all_kept = |state: &LateFrom, boundary: usize| {
        let from = state.iter().max().copied().unwrap_or(0);
        from == 0 || from + late.kept <= boundary
    };
    if !step.restore_gdn_copies.is_empty() && !all_kept(state, rows.start) {
        seen.unfinished_starts += 1;
    }
    let mut exact = rows.start;
    for (layer, from) in (late.first..late.end).zip(state.iter_mut()) {
        if layer >= stop {
            *from = rows.end;
            seen.late_dropped += rows.len();
            continue;
        }
        seen.late_run += rows.len();
        if exact > rows.start {
            *from = exact;
        }
        // A row is exact when its whole window is.
        if *from > 0 {
            exact = rows.end.min(rows.start.max(*from + late.window - 1));
        }
    }
    if decode || output {
        let (first_output, boundary) = if decode {
            (rows.start, rows.start)
        } else {
            (rows.end - 1, rows.end)
        };
        assert!(exact <= first_output, "words {rows:?} from stale windows");
        assert!(all_kept(state, boundary), "{state:?} at {rows:?}");
    }
}

fn lab() -> (Lab, Dice) {
    (Lab::new(600, SIZE).with_late_layers(LATE), Dice(29))
}

/// The tokens of the chunks that a lab reads until it has nothing left to do.
fn chunks(lab: &mut Lab, dice: &mut Dice) -> Vec<usize> {
    let mut chunks = Vec::new();
    while let Some(tokens) = lab.step(dice) {
        chunks.push(tokens);
    }
    chunks.retain(|&tokens| tokens > 0);
    chunks
}

#[test]
fn the_chunk_in_front_of_the_boundary_is_a_full_one() {
    let (mut lab, mut dice) = lab();
    let mut plain = Lab::new(600, SIZE);
    let prompt = dice.text(1_000);
    lab.ask(prompt.clone(), 1);
    plain.ask(prompt, 1);
    // Restart points at 256, 512 and 992. 736 comes too close to the last one.
    let with = chunks(&mut lab, &mut dice);
    let without = chunks(&mut plain, &mut dice);
    assert_eq!(with, [128, 128, 128, 128, 128, 128, 96, 128, 8]);
    assert_eq!(without, [128, 128, 128, 128, 128, 128, 128, 96, 8]);
    // 208 tokens in front of 992 and the 8 behind it need all four layers or a part of them.
    let seen = &lab.cards.seen;
    assert_eq!(seen.late_run + seen.late_dropped, 4 * 1_000);
    assert_eq!(seen.late_run, 4 * (128 + 8) + 2 * 96);
}

#[test]
fn an_unfinished_restart_point_serves_only_prompts_that_read_on_for_long_enough() {
    let (mut lab, mut dice) = lab();
    let long = dice.text(1_300);
    lab.ask(long.clone(), 1);
    assert_eq!(lab.finish(&mut dice), 1_300);
    // It left restart points at 512 and 1,024, exact again from 720 and from 1,232 on.
    let mut branch = |lab: &mut Lab, shared: usize, own: usize| {
        let mut prompt = long[..shared].to_vec();
        prompt.extend(dice.text(own));
        lab.ask(prompt, 3);
        let before = lab.cards.seen.unfinished_starts;
        let read = lab.finish(&mut dice);
        (read, lab.cards.seen.unfinished_starts > before)
    };
    assert_eq!(branch(&mut lab, 1_100, 133), (1_233 - 1_024, true));
    assert_eq!(branch(&mut lab, 1_100, 132), (1_232 - 512, true));
    // The first branch passed the place where they part, 1,088, with stale windows and left nothing there. The second
    // one was exact by then, so that short questions can start from there.
    assert_eq!(branch(&mut lab, 1_100, 60), (1_160 - 1_088, false));
}

#[test]
fn an_unfinished_restart_point_stays_unfinished_in_ram() {
    for (own, read) in [(133, 1_233 - 1_024), (132, 1_232 - 512)] {
        let (mut lab, mut dice) = lab();
        let long = dice.text(1_300);
        lab.ask(long.clone(), 1);
        lab.finish(&mut dice);
        // These take the slots on the cards.
        for _ in 0..4 {
            lab.ask(dice.text(40), 1);
        }
        lab.finish(&mut dice);
        let mut prompt = long[..1_100].to_vec();
        prompt.extend(dice.text(own));
        lab.ask(prompt, 3);
        assert_eq!(lab.finish(&mut dice), read);
        assert_eq!(lab.cards.seen.unfinished_starts, 1);
    }
}

#[test]
fn the_next_turn_goes_on_from_the_end_of_the_prompt() {
    let (mut lab, mut dice) = lab();
    let mut text = dice.text(1_300);
    for (own, read) in [(20, 1_300), (20, 24), (300, 28), (5, 312)] {
        lab.ask(text.clone(), 1);
        assert_eq!(lab.finish(&mut dice), read);
        text.extend(dice.text(own));
    }
    assert_eq!(lab.cards.seen.unfinished_starts, 0);
}

fn branch_with_late_layers(keep_answers: bool, on_card: usize, late: LateLayers) {
    let seen = branching_conversations(keep_answers, on_card, Some(late));
    let unfinished: usize = seen.iter().map(|s| s.unfinished_starts).sum();
    let dropped: usize = seen.iter().map(|s| s.late_dropped).sum();
    assert!(unfinished > 20 && dropped > 10_000, "{seen:?}");
}

#[test]
fn branching_conversations_never_read_a_stale_window() {
    branch_with_late_layers(false, 100, LATE);
}

#[test]
fn nor_do_these_conversations_when_answers_are_kept_and_blocks_move() {
    branch_with_late_layers(true, 60, LATE);
}

#[test]
fn nor_when_windows_reach_behind_the_restart_point_before() {
    let late = LateLayers {
        window: 100,
        ..LATE
    };
    branch_with_late_layers(false, 100, late);
}

const DEEPSEEK: LateLayers = LateLayers {
    first: 21,
    end: 40,
    window: 128,
    kept: 256,
};

/// A scheduler with the sizes of the DeepSeek server and no CPU RAM behind the cards.
fn deepseek(late: Option<LateLayers>) -> ContinuousScheduler {
    let pool = PagedKvPool::new(8_192, 16, true);
    let policy = SparseCheckpointPolicy::sparse_default()
        .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS);
    ContinuousScheduler::new(pool, 4, 4, 2_048, 131_072, true, 0, 0, vec![63])
        .with_pp_stages(1)
        .with_hybrid_prefix_cache(5, 64)
        .with_sparse_checkpoint_policy(policy)
        .with_late_layers(late)
}

/// Reads a prompt. Returns where it starts, and its chunks: tokens, and the layer they stop before.
fn read(scheduler: &mut ContinuousScheduler, prompt: Vec<i32>) -> (usize, Vec<(usize, usize)>) {
    let (tx, _rx) = mpsc::unbounded_channel();
    scheduler.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    let (mut start, mut chunks) = (None, Vec::new());
    while let Some(ScheduledWork::Standard(step)) = scheduler.schedule_next() {
        start = start.or(Some(step.input.positions[0] as usize));
        chunks.push((
            step.input.num_tokens as usize,
            step.prompt_stop.unwrap_or(40),
        ));
        scheduler.commit_step(&step, &[5], &tokenizer());
    }
    (start.unwrap(), chunks)
}

fn deepseek_chunks(len: usize, late: Option<LateLayers>) -> Vec<(usize, usize)> {
    read(&mut deepseek(late), Dice(3).text(len)).1
}

#[test]
fn a_deepseek_prompt_starts_from_the_last_point_that_is_exact_at_its_end() {
    let long = Dice(3).text(20_000);
    // What it left at 16,384 is exact again from 18,944 on.
    for (len, start) in [
        (18_945, 16_384),
        (18_944, 8_192),
        (10_753, 8_192),
        (10_752, 0),
    ] {
        let mut scheduler = deepseek(Some(DEEPSEEK));
        read(&mut scheduler, long.clone());
        let mut prompt = long[..len - 40].to_vec();
        prompt.extend(Dice(4).text(40));
        assert_eq!(read(&mut scheduler, prompt).0, start, "{len} tokens");
    }
}

#[test]
fn of_two_notes_about_a_restart_point_the_later_boundary_counts() {
    let mut scheduler = deepseek(Some(DEEPSEEK));
    for (note, exact) in [(500, 500), (400, 500), (600, 600)] {
        // RAM may still have the copy that belongs to the older note.
        scheduler.note_unfinished(7, note);
        assert_eq!(scheduler.late_exact_from(Some(7)), exact);
    }
    assert!(scheduler.can_start_from(7, 609) && !scheduler.can_start_from(7, 608));
    assert!(scheduler.can_start_from(8, 1));
}

#[test]
fn long_deepseek_prompts_run_little_more_than_half_of_the_layers() {
    // A usual turn of an agent. The last chunks are what the restart point at 5,696 leaves.
    let turn = [(2_048, 21), (1_600, 25), (2_048, 40), (4, 40)];
    assert_eq!(deepseek_chunks(5_700, Some(DEEPSEEK)), turn);
    for (len, share) in [(5_700, 0.80), (16_000, 0.65), (65_536, 0.555)] {
        let (with, without) = (
            deepseek_chunks(len, Some(DEEPSEEK)),
            deepseek_chunks(len, None),
        );
        let work = |chunks: &[(usize, usize)]| -> usize {
            chunks.iter().map(|&(tokens, stop)| tokens * stop).sum()
        };
        let ran = work(&with) as f64 / work(&without) as f64;
        println!("{len} tokens: {ran:.3} of the layers, {with:?}");
        assert_eq!(with.len(), without.len(), "no chunk more than before");
        assert!(ran < share, "{len} tokens: {ran:.3}");
    }
}
