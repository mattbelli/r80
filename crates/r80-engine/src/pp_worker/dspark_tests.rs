// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Tests of the plain decode subset beside speculative rounds.

use r80_models::StepInput;
use r80_models::blocks::Drafts;
const WIDTH: usize = 7;

use super::dspark::should_redraft_plain_subset;
use crate::pp_worker::adaptive_verify::resolve_step_graph_and_xfer;
use crate::pp_worker::radix_sync::{plan_micro_batches, reassemble_decode_dspark_with_logprobs};
use crate::pp_worker::wire::{Ahead, PpStepWire, PpWireFrame, STEP_MODE_PREFILL_DSPARK};

#[test]
fn plain_step_dspark_redraft_eligibility_and_reassembly() {
    let mut step = PpStepWire {
        input: StepInput {
            engram_lookahead: Vec::new(),
            lora_adapter_ids: Vec::new(),
            token_ids: vec![42, 43],
            positions: vec![256, 256],
            slot_mapping: Vec::new(),
            block_table: vec![0, 1],
            max_blocks_per_seq: 1,
            seq_lens: vec![257, 257],
            query_start_loc: vec![0, 1, 2],
            state_slots: vec![0, 1],
            reset_state_slots: Vec::new(),
            logit_token_indices: vec![0, 1],
            num_seqs: 2,
            num_tokens: 2,
            max_q_len: 1,
            max_kv_len: 257,
            is_pure_decode: true,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
        },
        graph_bucket: Some(2),
        temperatures: Vec::new(),
        top_ps: Vec::new(),
        top_ks: Vec::new(),
        min_ps: Vec::new(),
        repetition_penalties: Vec::new(),
        presence_penalties: Vec::new(),
        frequency_penalties: Vec::new(),
        logit_bias: Vec::new(),
        token_mask_bitmasks: Vec::new(),
        want_logprobs: Vec::new(),
        top_logprobs: Vec::new(),
        restore_state_copies: Vec::new(),
        save_state_copies: Vec::new(),
        prompt_stop: None,
        penalty_history_seeds: Vec::new(),
        all_greedy: true,
        seeds: vec![7, 8],
    };
    assert!(should_redraft_plain_subset(&step, &[0], 4, 5, 16384));
    assert!(!should_redraft_plain_subset(&step, &[0], 4, 5, 260));
    step.token_mask_bitmasks = vec![Some(vec![1u32]), None];
    assert!(!should_redraft_plain_subset(&step, &[0], 4, 5, 16384));
    assert!(should_redraft_plain_subset(&step, &[0, 1], 4, 5, 16384));
    step.want_logprobs = vec![false, true];
    assert!(!should_redraft_plain_subset(&step, &[0, 1], 4, 5, 16384));

    let frame = PpWireFrame {
        step,
        mode: STEP_MODE_PREFILL_DSPARK,
        ahead: Ahead::default(),
        micro_batch_id: 0,
        commit_slots: Vec::new(),
        commit_accept_idx: Vec::new(),
        kv_copy_src: Vec::new(),
        kv_copy_dst: Vec::new(),
        prefix_deltas: Vec::new(),
    };
    let (gkey, xfer, _) = resolve_step_graph_and_xfer(&frame, |_| true, |_, _| true);
    assert_eq!(gkey, None);
    assert_eq!(xfer, 2);

    let slices = plan_micro_batches(&[0, 1, 2, 3], 4);
    let replies: Vec<_> = slices
        .iter()
        .rev()
        .map(|s| {
            let i = s.seq_indices[0] as i32;
            (
                s.micro_batch_id,
                vec![100 + i],
                Drafts::from(vec![i * 10; WIDTH]),
                Vec::new(),
            )
        })
        .collect();
    let (toks, drafts, _) = reassemble_decode_dspark_with_logprobs(4, &slices, &replies).unwrap();
    assert_eq!(toks, vec![100, 101, 102, 103]);
    assert_eq!(drafts.of(4, 2), Some(Drafts::from(vec![20; WIDTH])));
}
