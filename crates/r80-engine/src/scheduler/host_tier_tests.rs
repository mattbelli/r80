// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — The CPU RAM tier against a model of the cards that checks every byte's origin.
//
// Each block and snapshot slot, on the cards and in RAM, holds the fingerprint of the text it was
// computed from. The model moves them in the order the stage workers do, and every step checks
// that whatever it builds on was computed from exactly the text in front of it. For models with late layers
// (`late_layers`) a snapshot also knows from which row on each of them is exact.

use std::collections::HashMap;
use std::time::Duration;

use r80_kv::{HiCacheEvictOp, HostTierSize, LENT_BLOCKS, PagedKvPool, SparseCheckpointPolicy};
use r80_models::LateLayers;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::late_layers::tests::{LateFrom, run_late_layers};
use super::{ContinuousScheduler, PointToKeep, ScheduledStep, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const BLOCK: usize = 16;
const ACTIVE_SLOTS: usize = 4;
const CARD_SNAPSHOTS: usize = 3;
const EMPTY: u64 = 0;
/// The word that ends an answer.
const END: i32 = 63;

pub(super) fn tokenizer() -> Tokenizer {
    let vocab: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        vocab.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

pub(super) struct Dice(pub(super) u64);

impl Dice {
    pub(super) fn roll(&mut self, sides: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % sides
    }

    pub(super) fn text(&mut self, len: usize) -> Vec<i32> {
        (0..len).map(|_| 1 + self.roll(60) as i32).collect()
    }
}

/// Fingerprint of `text[..n]` for every `n`.
fn fingerprints(text: &[i32]) -> Vec<u64> {
    let mut state = 0xcbf2_9ce4_8422_2325u64;
    let mut out = vec![state];
    for &token in text {
        state = (state ^ token as u64).wrapping_mul(0x0000_0100_0000_01b3);
        out.push(state);
    }
    out
}

/// What a snapshot slot holds: the text it was computed from, and for each late layer the first row from which on its
/// input was exact and it ran (0: all of them).
#[derive(Clone, Copy, Default)]
struct Snapshot {
    print: u64,
    late_from: LateFrom,
}

#[derive(Default, Debug)]
pub(super) struct Seen {
    blocks_out: usize,
    /// Those of them that went to lent blocks.
    blocks_lent: usize,
    snapshots_out: usize,
    blocks_back: usize,
    snapshots_back_alone: usize,
    snapshots_back_with_blocks: usize,
    staged: usize,
    answers_kept: usize,
    /// Blocks without room on the cards that steps read or wrote.
    visits_to_ram: usize,
    /// Rows times late layers that prompt steps ran and left out.
    pub(super) late_run: usize,
    pub(super) late_dropped: usize,
    /// Prompts that went on from a restart point whose late layers were not finished.
    pub(super) unfinished_starts: usize,
}

pub(super) struct Cards {
    pub(super) late: Option<LateLayers>,
    /// The blocks behind these have their rows in CPU RAM.
    on_card: usize,
    blocks: Vec<[u64; BLOCK]>,
    snapshots: Vec<Snapshot>,
    ram_blocks: Vec<[u64; BLOCK]>,
    ram_snapshots: Vec<Snapshot>,
    /// Words confirmed ahead of their block: written when the block first appears in a step.
    staged: HashMap<u64, Vec<(usize, u64)>>,
    pub(super) seen: Seen,
}

impl Cards {
    fn new(blocks: usize, size: HostTierSize) -> Self {
        Self {
            late: None,
            on_card: blocks,
            blocks: vec![[EMPTY; BLOCK]; blocks],
            snapshots: vec![Snapshot::default(); ACTIVE_SLOTS + 1 + CARD_SNAPSHOTS],
            ram_blocks: vec![[EMPTY; BLOCK]; size.blocks],
            ram_snapshots: vec![Snapshot::default(); size.snapshots],
            staged: HashMap::new(),
            seen: Seen::default(),
        }
    }

    fn move_out(&mut self, ops: &[HiCacheEvictOp]) {
        for op in ops {
            if let Some(host) = op.host_snapshot_slot {
                self.ram_snapshots[host] = self.snapshots[op.gdn_snapshot_slot.unwrap()];
                self.seen.snapshots_out += 1;
            } else {
                assert_eq!(op.gdn_snapshot_slot, None);
                let block = self.blocks[op.l1_block_id];
                if let Some(lent) = op.l2_slot_id.checked_sub(LENT_BLOCKS) {
                    // Neighbours travel in one copy, so no target may be a source.
                    assert!(op.l1_block_id < self.on_card && lent >= self.on_card);
                    self.blocks[lent] = block;
                    self.seen.blocks_lent += 1;
                } else {
                    self.ram_blocks[op.l2_slot_id] = block;
                }
                self.seen.blocks_out += 1;
            }
        }
    }

    /// Keeps the end of the answer of sequence `id`, that has written `text`.
    fn keep(&mut self, point: &PointToKeep, id: u64, text: &[i32]) {
        for (position, print) in self.staged.remove(&id).unwrap_or_default() {
            if let Some(&block) = point.blocks.get(position / BLOCK) {
                self.blocks[block as usize][position % BLOCK] = print;
            }
        }
        let prints = fingerprints(text);
        for position in 0..point.end {
            let block = point.blocks[position / BLOCK] as usize;
            assert_eq!(
                self.blocks[block][position % BLOCK],
                prints[position + 1],
                "seq {id}: the answer kept at {} has a wrong row at {position}",
                point.end
            );
        }
        // The slot went on from there, but only with words of this sequence.
        let now = self.snapshots[point.slot as usize];
        assert!(prints[point.end..].contains(&now.print));
        self.snapshots[point.kept as usize] = Snapshot {
            print: prints[point.end],
            ..now
        };
        self.seen.answers_kept += 1;
    }

    fn move_tier(&mut self, step: &ScheduledStep) {
        self.move_out(&step.hicache_evict_ops);
        let with_blocks = step
            .hicache_prefetch_ops
            .iter()
            .any(|op| op.host_snapshot_slot.is_none());
        for op in &step.hicache_prefetch_ops {
            if let Some(host) = op.host_snapshot_slot {
                self.snapshots[op.dst_gdn_snapshot_slot.unwrap()] = self.ram_snapshots[host];
                if with_blocks {
                    self.seen.snapshots_back_with_blocks += 1;
                } else {
                    self.seen.snapshots_back_alone += 1;
                }
            } else {
                assert_eq!(op.dst_gdn_snapshot_slot, None);
                self.blocks[op.dst_l1_block_id] = match op.l2_slot_id.checked_sub(LENT_BLOCKS) {
                    Some(lent) => self.blocks[lent],
                    None => self.ram_blocks[op.l2_slot_id],
                };
                self.seen.blocks_back += 1;
            }
        }
    }

    /// Runs one step. `texts` holds each prompt with the words written so far, and `confirmed` how
    /// many words of a writing sequence this step puts into context (1 without speculation).
    fn run(
        &mut self,
        step: &ScheduledStep,
        texts: &HashMap<u64, Vec<i32>>,
        confirmed: &[Vec<i32>],
    ) {
        self.move_tier(step);
        let input = &step.input;
        let width = input.max_blocks_per_seq as usize;
        let table = |row: usize| &input.block_table[row * width..(row + 1) * width];
        for (row, meta) in step.seqs.iter().enumerate() {
            let staged = self.staged.remove(&meta.seq_id).unwrap_or_default();
            if !input.is_pure_decode {
                // Paused to make room and read again: its staged words went with its slot.
                continue;
            }
            for (position, print) in staged {
                let block = table(row)[position / BLOCK] as usize;
                self.blocks[block][position % BLOCK] = print;
            }
        }
        for &(from, to) in &step.restore_gdn_copies {
            self.snapshots[to as usize] = self.snapshots[from as usize];
        }
        for &slot in &input.reset_state_slots {
            self.snapshots[slot as usize] = Snapshot {
                print: fingerprints(&[])[0],
                ..Snapshot::default()
            };
        }
        for (row, meta) in step.seqs.iter().enumerate() {
            let first = input.query_start_loc[row] as usize;
            let last = input.query_start_loc[row + 1] as usize;
            let start = input.positions[first] as usize;
            let mut text = texts[&meta.seq_id].clone();
            let mut end = start + (last - first);
            if input.is_pure_decode {
                assert_eq!(input.token_ids[first], text[start]);
                let written = &confirmed[row];
                text.extend_from_slice(&written[..written.len() - 1]);
                end = start + written.len();
            } else {
                assert_eq!(input.token_ids[first..last], text[start..end]);
            }
            let used = table(row).iter().take(end.div_ceil(BLOCK));
            self.seen.visits_to_ram += used.filter(|&&b| b >= self.on_card as i32).count();
            let prints = fingerprints(&text);
            let slot = input.state_slots[row] as usize;
            assert_eq!(
                self.snapshots[slot].print, prints[start],
                "seq {} resumes at {start} from the wrong snapshot",
                meta.seq_id
            );
            for position in 0..start {
                let block = table(row)[position / BLOCK] as usize;
                assert_eq!(
                    self.blocks[block][position % BLOCK],
                    prints[position + 1],
                    "seq {} at {start}: wrong context at {position} in block {block}",
                    meta.seq_id
                );
            }
            for position in start..end {
                let print = prints[position + 1];
                match table(row).get(position / BLOCK) {
                    Some(&block) if block >= 0 => {
                        self.blocks[block as usize][position % BLOCK] = print;
                    }
                    _ => {
                        self.seen.staged += 1;
                        let later = self.staged.entry(meta.seq_id).or_default();
                        later.push((position, print));
                    }
                }
            }
            self.snapshots[slot].print = prints[end];
            if let Some(late) = self.late {
                let state = &mut self.snapshots[slot].late_from;
                run_late_layers(
                    late,
                    state,
                    &mut self.seen,
                    start..end,
                    step,
                    meta.produces_output,
                );
            }
        }
        for &(from, to) in &step.save_gdn_copies {
            self.snapshots[to as usize] = self.snapshots[from as usize];
        }
    }
}

fn scheduler(card_blocks: usize, size: HostTierSize) -> ContinuousScheduler {
    let pool = PagedKvPool::new(card_blocks, BLOCK, true);
    let mut scheduler = ContinuousScheduler::new(
        pool,
        ACTIVE_SLOTS,
        ACTIVE_SLOTS,
        128,
        4_096,
        true,
        0,
        0,
        vec![END],
    )
    .with_pp_stages(1)
    .with_hybrid_prefix_cache((ACTIVE_SLOTS + 1) as i32, CARD_SNAPSHOTS)
    .with_sparse_checkpoint_policy(
        SparseCheckpointPolicy::sparse_default().with_retention_interval(256),
    )
    .with_even_turns();
    scheduler.enable_host_tier(size, card_blocks);
    scheduler
}

pub(super) struct Lab {
    scheduler: ContinuousScheduler,
    pub(super) cards: Cards,
    tokenizer: Tokenizer,
    texts: HashMap<u64, Vec<i32>>,
    open: Vec<(u64, CancellationToken, mpsc::UnboundedReceiver<TokenOutput>)>,
    next_id: u64,
    /// Words per round of the sequences that the dice do not decide about.
    pace: HashMap<u64, usize>,
    /// The next round ends all answers.
    ending: bool,
}

impl Lab {
    fn that_keeps_answers(card_blocks: usize, size: HostTierSize) -> Self {
        let mut lab = Self::new(card_blocks, size);
        lab.scheduler = lab.scheduler.with_kept_answers();
        lab
    }

    /// The cards run a model with these late layers.
    pub(super) fn with_late_layers(mut self, late: LateLayers) -> Self {
        assert_eq!(late.end - late.first, LateFrom::default().len());
        self.scheduler = self.scheduler.with_late_layers(Some(late));
        self.cards.late = Some(late);
        self
    }

    pub(super) fn new(card_blocks: usize, size: HostTierSize) -> Self {
        Self {
            scheduler: scheduler(card_blocks, size),
            cards: Cards::new(card_blocks, size),
            tokenizer: tokenizer(),
            texts: HashMap::new(),
            open: Vec::new(),
            next_id: 1,
            pace: HashMap::new(),
            ending: false,
        }
    }

    /// The cards have room for the first `blocks` only, and the scheduler knows it or not.
    fn with_room_for(mut self, blocks: usize, known: bool) -> Self {
        self.cards.on_card = blocks;
        if known {
            let pool = &mut self.scheduler.kv_pool;
            pool.set_blocks_on_card(blocks, Duration::ZERO);
        }
        self
    }

    pub(super) fn ask(&mut self, prompt: Vec<i32>, max_tokens: usize) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        self.texts.insert(id, prompt.clone());
        self.scheduler.enqueue(GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: cancel.clone(),
            tx,
        });
        self.open.push((id, cancel, rx));
        id
    }

    /// Runs one step and returns how many tokens it read, or `None` when nothing is due.
    pub(super) fn step(&mut self, dice: &mut Dice) -> Option<usize> {
        let ScheduledWork::Standard(step) = self.scheduler.schedule_next()? else {
            panic!("no other kind of step is planned here");
        };
        let writing = step.input.is_pure_decode;
        let confirmed: Vec<Vec<i32>> = step
            .seqs
            .iter()
            .map(|meta| {
                let words = match self.pace.get(&meta.seq_id) {
                    _ if !writing => 1,
                    Some(&words) => words,
                    None => 1 + dice.roll(6),
                };
                let mut text = dice.text(words);
                if writing && self.ending {
                    text.push(END);
                }
                text
            })
            .collect();
        self.cards.run(&step, &self.texts, &confirmed);
        if writing {
            self.scheduler
                .commit_pp_spec_step(&step, &confirmed, None, Some(&[]), &self.tokenizer);
        } else {
            let tokens: Vec<i32> = confirmed.iter().map(|words| words[0]).collect();
            self.scheduler.commit_step(&step, &tokens, &self.tokenizer);
        }
        for (meta, words) in step.seqs.iter().zip(&confirmed) {
            if meta.produces_output {
                self.texts.get_mut(&meta.seq_id).unwrap().extend(words);
            }
        }
        for point in self.scheduler.take_points_to_keep() {
            self.cards.move_out(&point.out);
            let slots = &step.input.state_slots;
            let row = slots.iter().position(|&s| s == point.slot).unwrap();
            let id = step.seqs[row].seq_id;
            self.cards.keep(&point, id, &self.texts[&id]);
        }
        Some(if writing {
            0
        } else {
            step.input.num_tokens as usize
        })
    }

    pub(super) fn finish(&mut self, dice: &mut Dice) -> usize {
        let mut read = 0;
        for _ in 0..10_000 {
            match self.step(dice) {
                Some(tokens) => read += tokens,
                None if !self.scheduler.has_work() => return read,
                None => {}
            }
        }
        panic!("work is left over");
    }
}

pub(super) const SIZE: HostTierSize = HostTierSize {
    blocks: 2_000,
    block_bytes: 1_000,
    snapshots: 40,
    snapshot_bytes: 50_000,
};

#[test]
fn a_prompt_resumes_from_a_snapshot_in_ram_while_its_blocks_are_on_the_cards() {
    let mut lab = Lab::new(400, SIZE);
    let mut dice = Dice(7);
    let prompt = dice.text(700);
    lab.ask(prompt.clone(), 4);
    assert_eq!(lab.finish(&mut dice), 700);
    // Four short prompts take the three snapshot slots, but leave plenty of blocks alone.
    for _ in 0..4 {
        let other = dice.text(40);
        lab.ask(other, 4);
    }
    lab.finish(&mut dice);

    let mut longer = prompt;
    longer.extend(dice.text(30));
    lab.ask(longer, 4);
    let read = lab.finish(&mut dice);
    assert_eq!(read, 730 - 688, "only the text after the last snapshot");
    assert!(lab.cards.seen.snapshots_back_alone > 0);
    assert_eq!(lab.cards.seen.blocks_back, 0);
}

#[test]
fn a_prompt_resumes_when_both_its_blocks_and_snapshot_are_in_ram() {
    let mut lab = Lab::new(100, SIZE);
    let mut dice = Dice(11);
    let prompt = dice.text(700);
    lab.ask(prompt.clone(), 4);
    lab.finish(&mut dice);
    for _ in 0..4 {
        let other = dice.text(1_200);
        lab.ask(other, 4);
        lab.finish(&mut dice);
    }

    let mut longer = prompt;
    longer.extend(dice.text(30));
    lab.ask(longer, 4);
    assert_eq!(lab.finish(&mut dice), 730 - 688);
    assert_eq!(lab.cards.seen.snapshots_back_with_blocks, 1);
    assert_eq!(lab.cards.seen.blocks_back, 688 / BLOCK);
}

#[test]
fn the_next_turn_reads_only_what_is_new() {
    let mut lab = Lab::that_keeps_answers(400, SIZE);
    let mut dice = Dice(13);
    let prompt = dice.text(300);
    let first = lab.ask(prompt.clone(), 100);
    assert_eq!(lab.finish(&mut dice), 300);

    // The whole text so far, and a few words more. Nobody has read the last word of the answer.
    let mut longer = lab.texts[&first][..400].to_vec();
    longer.extend(dice.text(30));
    let second = lab.ask(longer.clone(), 3);
    assert_eq!(lab.finish(&mut dice), 430 - 384);
    assert_eq!(
        lab.cards.seen.answers_kept, 1,
        "three words are not worth it"
    );

    // Without the answer it goes on behind the first prompt, as before.
    let mut without = prompt;
    without.extend(dice.text(30));
    lab.ask(without, 3);
    assert_eq!(lab.finish(&mut dice), 330 - 288);

    // Another conversation gets the slots of what came before the end of the second prompt first.
    lab.ask(dice.text(1_500), 3);
    lab.finish(&mut dice);
    let mut third = lab.texts[&second][..432].to_vec();
    assert_eq!(third[..430], longer);
    third.extend(dice.text(20));
    lab.ask(third, 3);
    assert_eq!(lab.finish(&mut dice), 452 - 416);
}

#[test]
fn an_answer_may_take_the_slot_of_another_one_that_ends_with_it() {
    let mut lab = Lab::that_keeps_answers(600, SIZE);
    let mut dice = Dice(17);
    let short = lab.ask(dice.text(1_200), 4_000);
    let long = lab.ask(dice.text(1_200), 4_000);
    lab.pace = HashMap::from([(short, 1), (long, 5)]);
    while lab.texts[&long].len() < 2_400 {
        lab.step(&mut dice);
    }
    // Two of the three slots hold the ends of the prompts.
    assert_eq!(lab.cards.seen.snapshots_out, 0);
    lab.ending = true;
    while lab.scheduler.running_count() > 0 {
        lab.step(&mut dice);
    }
    lab.ending = false;
    assert_eq!(lab.cards.seen.answers_kept, 2);
    assert_eq!(lab.cards.seen.snapshots_out, 1);

    // What had to go is in RAM as it should have been on the card.
    for id in [short, long] {
        let mut longer = lab.texts[&id].clone();
        let kept = (longer.len() - 1) / BLOCK * BLOCK;
        longer.extend(dice.text(30));
        let words = longer.len();
        lab.ask(longer, 3);
        assert_eq!(lab.finish(&mut dice), words - kept);
    }
    assert!(lab.cards.seen.snapshots_back_alone > 0);
}

#[test]
fn idle_conversations_make_room_on_the_cards() {
    // Five conversations of three turns take turns. Two of them fit on the cards, four into all blocks.
    let run = |known| {
        let mut lab = Lab::new(400, SIZE).with_room_for(220, known);
        let mut dice = Dice(19);
        let mut texts: Vec<Vec<i32>> = (0..5).map(|_| dice.text(1_300)).collect();
        let mut read = 0;
        for _ in 0..3 {
            for text in &mut texts {
                let id = lab.ask(text.clone(), 30);
                read += lab.finish(&mut dice);
                text.clone_from(&lab.texts[&id]);
                text.extend(dice.text(20));
            }
        }
        (lab.cards.seen.visits_to_ram, read)
    };
    let ((before, read), (after, read_again)) = (run(false), run(true));
    assert!(before > 1_000, "{before}");
    assert_eq!(after, 0);
    assert_eq!(read, read_again, "nothing is read twice for it");
}

#[test]
fn two_long_conversations_take_turns_without_reading_anything_twice() {
    // Either of them fills the cards alone, and the RAM tier has not quite enough room for both.
    let size = HostTierSize {
        blocks: 433,
        ..SIZE
    };
    let mut lab = Lab::new(370, size).with_room_for(219, true);
    let mut dice = Dice(23);
    let mut texts = [dice.text(3_700), dice.text(3_700)];
    for turn in 0..4 {
        for text in &mut texts {
            let id = lab.ask(text.clone(), 30);
            let read = lab.finish(&mut dice);
            // The answer before, the question and what shares a block with them.
            assert!(turn == 0 || read < 70, "turn {turn} read {read} words");
            text.clone_from(&lab.texts[&id]);
            text.extend(dice.text(20));
        }
    }
}

#[test]
fn a_conversation_larger_than_the_cards_comes_back_whole() {
    // 140 of 240 blocks have room on the cards. The long conversation needs 230, the other one 110. While one of them
    // comes back, its blocks are in both places, so 244 is the least that can do.
    for places in [300, 244] {
        let size = HostTierSize {
            blocks: places,
            ..SIZE
        };
        let mut lab = Lab::new(240, size).with_room_for(140, true);
        let mut dice = Dice(places as u64);
        let mut texts = [dice.text(3_500), dice.text(1_600)];
        for turn in 0..4 {
            for text in &mut texts {
                let id = lab.ask(text.clone(), 30);
                let read = lab.finish(&mut dice);
                let expected = if turn == 0 {
                    text.len()..text.len() + 1
                } else {
                    // The rest of a block, the answer before and the question.
                    1..16 + 35 + 20 + 1
                };
                let case = format!("{places} places, turn {turn}");
                assert!(expected.contains(&read), "{case}: {read} words");
                text.clone_from(&lab.texts[&id]);
                text.extend(dice.text(20));
            }
        }
    }
}

#[test]
fn hundreds_of_branching_conversations_never_build_on_the_wrong_context() {
    branching_conversations(false, 100, None);
}

#[test]
fn nor_do_they_when_the_ends_of_answers_are_kept() {
    branching_conversations(true, 100, None);
}

#[test]
fn nor_do_they_when_some_blocks_have_no_room_on_the_cards() {
    branching_conversations(true, 60, None);
}

/// `on_card`: the percentage of the blocks that has room on the cards.
pub(super) fn branching_conversations(
    keep_answers: bool,
    on_card: usize,
    late: Option<LateLayers>,
) -> Vec<Seen> {
    let mut all = Vec::new();
    // Room in RAM for a fraction of what is read, so that it also has to forget.
    for (seed, card_blocks, size) in [
        (1, 200, SIZE),
        (2, 120, SIZE),
        (
            3,
            200,
            HostTierSize {
                snapshots: 5,
                ..SIZE
            },
        ),
        (4, 120, HostTierSize { blocks: 90, ..SIZE }),
        (
            5,
            160,
            HostTierSize {
                blocks: 150,
                snapshots: 2,
                ..SIZE
            },
        ),
        // The slot for a snapshot that comes back may cost its place in RAM.
        (
            6,
            200,
            HostTierSize {
                snapshots: 1,
                ..SIZE
            },
        ),
    ] {
        let mut dice = Dice(seed);
        let (mut lab, longest_answer) = if keep_answers {
            (Lab::that_keeps_answers(card_blocks, size), 250)
        } else {
            (Lab::new(card_blocks, size), 60)
        };
        lab = lab.with_room_for(card_blocks * on_card / 100, true);
        if let Some(late) = late {
            lab = lab.with_late_layers(late);
        }
        let system = dice.text(300);
        let mut histories: Vec<Vec<i32>> = vec![system];
        let (mut asked, mut cancelled) = (0usize, 0usize);
        for _ in 0..20_000 {
            if asked == 250 && lab.open.is_empty() {
                break;
            }
            if asked < 250 && lab.open.len() < 6 && dice.roll(3) == 0 {
                // Usually the newest conversations go on, sometimes an old one branches off.
                let reach = if dice.roll(4) == 0 {
                    histories.len()
                } else {
                    8
                };
                let from = histories.len() - 1 - dice.roll(reach.min(histories.len()));
                let mut prompt = histories[from].clone();
                if prompt.len() > 1_400 {
                    prompt.truncate(BLOCK * (1 + dice.roll(80)));
                }
                let more = 1 + dice.roll(200);
                prompt.extend(dice.text(more));
                let words = 1 + dice.roll(longest_answer);
                lab.ask(prompt, words);
                asked += 1;
            }
            if dice.roll(40) == 0 && !lab.open.is_empty() {
                let pick = dice.roll(lab.open.len());
                lab.open[pick].1.cancel();
                cancelled += 1;
            }
            lab.step(&mut dice);
            let texts = &lab.texts;
            lab.open.retain_mut(|(id, cancel, rx)| {
                let mut done = cancel.is_cancelled();
                while let Ok(word) = rx.try_recv() {
                    done |= word.finish_reason.is_some();
                }
                if done {
                    histories.push(texts[id].clone());
                }
                !done
            });
        }
        assert!(lab.open.is_empty(), "seed {seed}: requests left over");
        lab.finish(&mut dice);
        all.push(lab.cards.seen);
        let Some(seen) = all.last() else { continue };
        println!("seed {seed}: {seen:?}, {cancelled} cancelled");
        if size.snapshots == 1 {
            // Hardly anything can come back. What counts is that nothing went on from the wrong context.
            continue;
        }
        assert!(cancelled > 10 && seen.staged > 100, "{seen:?}");
        assert_eq!(keep_answers, seen.answers_kept > 10, "{seen:?}");
        assert_eq!(on_card < 100, seen.blocks_lent > 0, "{seen:?}");
        assert!(
            seen.blocks_out > 100 && seen.snapshots_out > 100,
            "{seen:?}"
        );
        assert!(
            seen.blocks_back > 0 && seen.snapshots_back_alone > 0,
            "{seen:?}"
        );
    }
    all
}
