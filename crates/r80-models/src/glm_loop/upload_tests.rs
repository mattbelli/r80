// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The card gets the numbers of a step as they were when the step was prepared, however late it comes to
// read them. A rank that has nothing to report prepares the next step while its card still works on the last one.

use anyhow::Result;
use r80_ops::mem as ops_mem;
use r80_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Session};

use crate::blocks::{StepDeviceStaging, StepStagingConfig};

use super::bench::{BLOCK, Seq, step_input};

const CONTEXT: usize = 256;

#[test]
#[ignore = "needs a free card"]
fn a_late_card_gets_its_own_step_gpu() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let cfg = StepStagingConfig {
        max_step_tokens: 64,
        max_batch: 4,
        max_pad_tokens: 64,
        max_blocks_per_seq_cap: CONTEXT / BLOCK,
        dummy_kv_block: 0,
        dummy_state_slot: 3,
        has_slot_mapping: false,
        has_state_slots: true,
        has_token_to_seq: true,
        has_mrope_positions: true,
    };
    let mut io = StepDeviceStaging::alloc(&sess, &cfg, stream)?;
    let words: Vec<i32> = (0..997).collect();
    let seq = |slot| Seq::new(slot, CONTEXT);
    let mut own = step_input(&words, &[(seq(0), 0..40), (seq(1), 7..17)], CONTEXT);
    own.mrope_positions = Some((0..50).map(|i| [i, 2 * i, 3 * i]).collect());
    let mut next = step_input(&words, &[(seq(2), 99..129), (seq(0), 40..60)], CONTEXT);
    next.mrope_positions = Some(vec![[7, 8, 9]; 50]);

    // Copies of half a gigabyte keep the card busy until long after both steps are prepared.
    let load = sess.alloc_buffer(1 << 30)?;
    for _ in 0..100 {
        let from = DevicePtr::from_buf_offset(&load, 1 << 29);
        ops_mem::memcpy_d2d_async(DeviceMutPtr::from_buf(&load), from, 1 << 29, stream)?;
    }
    io.upload_step(&own, |slot| slot + 10, stream)?;
    let flat = |axes: &[[i32; 3]]| axes.iter().flatten().copied().collect::<Vec<i32>>();
    let seq_of = [vec![0; 40], vec![1; 10]].concat();
    let axes = own.mrope_positions.as_deref().map(flat);
    let wanted: [(&str, Option<&DeviceBuffer>, Vec<i32>); 8] = [
        ("words", Some(&io.d_token_ids), own.token_ids),
        ("positions", Some(&io.d_positions), own.positions),
        ("blocks", Some(&io.d_block_table), own.block_table),
        ("lengths", Some(&io.d_seq_lens), own.seq_lens),
        ("starts", Some(&io.d_query_start_loc), own.query_start_loc),
        ("sequences", Some(&io.d_token_to_seq), seq_of),
        ("slots", Some(&io.d_state_slots), vec![10, 11]),
        (
            "axes",
            io.d_mrope_positions.as_ref(),
            axes.unwrap_or_default(),
        ),
    ];
    let mut kept = Vec::new();
    for (name, buffer, want) in wanted {
        let copy = sess.alloc_buffer(want.len() * 4)?;
        if let Some(buffer) = buffer {
            let from = DevicePtr::from_buf(buffer);
            ops_mem::memcpy_d2d_async(DeviceMutPtr::from_buf(&copy), from, copy.len(), stream)?;
        }
        kept.push((name, copy, want));
    }
    io.upload_step(&next, |slot| slot + 20, stream)?;

    for (name, copy, want) in kept {
        let got: Vec<i32> =
            ops_mem::read_device_vec(DevicePtr::from_buf(&copy), want.len(), stream)?;
        assert_eq!(got, want, "{name}");
    }
    Ok(())
}
