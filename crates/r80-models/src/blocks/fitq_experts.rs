// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Routed experts in the FITQ trellis format: binding of a packed layer and chunked dispatch.

use std::ptr;

use anyhow::{Result, bail};
use r80_ops::mem as ops_mem;
use r80_ops::moe as ops_moe;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatDtype, OnecatMoeFitqDesc, OnecatStream,
    Session,
};
use r80_weights::WeightArena;

pub(crate) struct FitqExpertWeights {
    pub(crate) d_ptrs: DeviceBuffer, // [num_experts, 3, 3] i64 device pointers
    pub(crate) inter_local: i32,
    pub(crate) code_gate: i32,
    pub(crate) code_up: i32,
    pub(crate) code_down: i32,
    pub(crate) unit_gate: f32,
    pub(crate) unit_up: f32,
    pub(crate) unit_down: f32,
    pub(crate) rot_in_gu: i32,
    pub(crate) shared_gu_suh: bool,
    pub(crate) shared_down_signs: bool,
}

impl FitqExpertWeights {
    /// Scratch for steps of up to `tokens` tokens in one piece.
    pub(crate) fn workspace_bytes(
        &self,
        tokens: i32,
        hidden_size: i32,
        top_k: i32,
        num_experts: i32,
    ) -> Result<usize> {
        ops_moe::moe_fitq_workspace_bytes(
            tokens,
            hidden_size,
            self.inter_local,
            top_k,
            num_experts,
            self.code_down,
            self.shared_gu_suh,
        )
    }
}

/// Binds a FITQ layer from `.1cw` arena tensors and builds its `[E, 3, 3]` pointer table.
pub(crate) fn bind_fitq_layer(
    sess: &Session,
    arena: &WeightArena,
    lp: &str,
    num_experts: i32,
    stream: OnecatStream,
) -> Result<FitqExpertWeights> {
    let (meta_t, meta_raw) = arena.get(&format!("{lp}.ffn.experts.fitq_meta"))?;
    if (meta_t.nbytes as usize) < 15 * 4 {
        bail!("{lp}.ffn.experts.fitq_meta nbytes={} < 60", meta_t.nbytes);
    }
    let mut meta = [0i32; 15];
    ops_mem::memcpy_d2h_slice_async(&mut meta, DevicePtr::from_raw(meta_raw), stream)?;
    ops_mem::stream_sync(stream)?;

    let inter_local = meta[0];
    let code_gate = meta[1];
    let code_up = meta[2];
    let code_down = meta[3];
    let rot_in_gu = meta[4];
    let rot_in_down = meta[5];
    let rot_out = meta[6];
    if rot_in_down != 128 || rot_out != 128 {
        bail!("{lp}: unsupported FITQ rot_in_down={rot_in_down} rot_out={rot_out} (expected 128)");
    }
    let shared_gu_suh = meta[7] != 0;
    let shared_down_signs = meta[14] != 0;
    let unit_gate = f32::from_bits(meta[11] as u32);
    let unit_up = f32::from_bits(meta[12] as u32);
    let unit_down = f32::from_bits(meta[13] as u32);

    let e_cnt = num_experts.max(1) as usize;
    let req = |suf: &str| -> Result<(u64, u64, i64)> {
        let key = format!("{lp}.ffn.experts.{suf}");
        let (m, raw) = arena.get(&key)?;
        let rows0 = m.shape.first().copied().unwrap_or(0);
        Ok((DevicePtr::from_raw(raw).as_u64(), m.nbytes, rows0))
    };

    let (w1_t, w1_t_b, _) = req("fitq_w1.trellis")?;
    let (w3_t, w3_t_b, _) = req("fitq_w3.trellis")?;
    let (w2_t, w2_t_b, _) = req("fitq_w2.trellis")?;
    let (w1_u, w1_u_b, w1_u_r0) = req("fitq_w1.suh")?;
    let (w3_u, w3_u_b, w3_u_r0) = if arena.has(&format!("{lp}.ffn.experts.fitq_w3.suh")) {
        req("fitq_w3.suh")?
    } else {
        (w1_u, w1_u_b, w1_u_r0)
    };
    let (w1_v, w1_v_b, _) = req("fitq_w1.svh")?;
    let (w3_v, w3_v_b, _) = req("fitq_w3.svh")?;
    let (w2_u, w2_u_b, _) = req("fitq_w2.suh")?;
    let (w2_v, w2_v_b, _) = req("fitq_w2.svh")?;

    let stride_e = |bytes: u64, rows0: i64| -> u64 {
        if rows0 <= 1 {
            0
        } else {
            bytes / (e_cnt as u64)
        }
    };
    // Where the trellis of each gate, up and down starts, with its code in the bits from 56 on if every expert has its own.
    let starts_key = format!("{lp}.ffn.experts.fitq_starts");
    let mut starts = vec![0i64; e_cnt * 3];
    if arena.has(&starts_key) {
        let (t, raw) = arena.get(&starts_key)?;
        if t.nbytes as usize != starts.len() * 8 {
            bail!("{starts_key} has {} bytes for {e_cnt} experts", t.nbytes);
        }
        ops_mem::memcpy_d2h_slice_async(&mut starts, DevicePtr::from_raw(raw), stream)?;
        ops_mem::stream_sync(stream)?;
        // The highest bits say how much narrower an expert is than the others.
        let two_widths = starts.iter().any(|start| *start as u64 >> 60 != 0);
        if two_widths && r80_ops::runtime::query_backend_info()?.arch_name == "sm70" {
            bail!("{lp}: only the A100's kernels take experts of different width in one layer");
        }
    } else {
        let strides = [w1_t_b, w3_t_b, w2_t_b].map(|bytes| (bytes / e_cnt as u64) as i64);
        for (i, start) in starts.iter_mut().enumerate() {
            *start = (i / 3) as i64 * strides[i % 3];
        }
    }
    let s_w1_u = stride_e(w1_u_b, w1_u_r0);
    let s_w3_u = stride_e(w3_u_b, w3_u_r0);
    let s_w1_v = w1_v_b / (e_cnt as u64);
    let s_w3_v = w3_v_b / (e_cnt as u64);
    let s_w2_u = w2_u_b / (e_cnt as u64);
    let s_w2_v = w2_v_b / (e_cnt as u64);

    let mut host_ptrs = vec![0i64; e_cnt * 9];
    for e in 0..e_cnt {
        let eu = e as u64;
        let base = e * 9;
        // proj 0 = gate (w1): [trellis, suh, svh]
        host_ptrs[base] = w1_t as i64 + starts[3 * e];
        host_ptrs[base + 1] = (w1_u + eu * s_w1_u) as i64;
        host_ptrs[base + 2] = (w1_v + eu * s_w1_v) as i64;
        // proj 1 = up (w3): [trellis, suh, svh]
        host_ptrs[base + 3] = w3_t as i64 + starts[3 * e + 1];
        host_ptrs[base + 4] = (w3_u + eu * s_w3_u) as i64;
        host_ptrs[base + 5] = (w3_v + eu * s_w3_v) as i64;
        // proj 2 = down (w2): [trellis, suh, svh]
        host_ptrs[base + 6] = w2_t as i64 + starts[3 * e + 2];
        host_ptrs[base + 7] = (w2_u + eu * s_w2_u) as i64;
        host_ptrs[base + 8] = (w2_v + eu * s_w2_v) as i64;
    }

    let d_ptrs = sess.alloc_buffer(host_ptrs.len() * 8)?;
    d_ptrs.copy_from_host_slice(&host_ptrs, stream)?;
    Ok(FitqExpertWeights {
        d_ptrs,
        inter_local,
        code_gate,
        code_up,
        code_down,
        unit_gate,
        unit_up,
        unit_down,
        rot_in_gu,
        shared_gu_suh,
        shared_down_signs,
    })
}

/// Runs the routed experts on FP16 rows and writes this rank's part of the sum, in FP32 or FP16, in
/// as few chunks as `ws_bytes` allows. `swiglu_limit <= 0` leaves the activation unclamped. A step of up to 64 tokens
/// can add FP16 rows that are there once the event has passed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_fitq_experts(
    sess: &Session,
    fq: &FitqExpertWeights,
    hidden_in: DevicePtr,
    expert_ids: DevicePtr,
    expert_weights: DevicePtr,
    output: DeviceMutPtr,
    output_dtype: OnecatDtype,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    num_tokens: i32,
    num_experts: i32,
    top_k: i32,
    hidden_size: i32,
    swiglu_limit: f32,
    addend: Option<(DevicePtr, &Event)>,
    stream: OnecatStream,
) -> Result<()> {
    if num_tokens <= 0 {
        return Ok(());
    }
    let out_bytes = if output_dtype == OnecatDtype::ONECAT_DTYPE_FP32 {
        4
    } else {
        2
    };
    let make_desc = |start: i32, count: i32| OnecatMoeFitqDesc {
        hidden_states: hidden_in
            .byte_add((start as usize) * (hidden_size as usize) * 2)
            .as_ptr(),
        topk_ids: expert_ids
            .byte_add((start as usize) * (top_k as usize) * 4)
            .as_ptr(),
        topk_weights: expert_weights
            .byte_add((start as usize) * (top_k as usize) * 4)
            .as_typed_ptr::<f32>(),
        packed_ptrs: DevicePtr::from_buf(&fq.d_ptrs).as_typed_ptr::<i64>(),
        expert_map: ptr::null(),
        output: output
            .byte_add((start as usize) * (hidden_size as usize) * out_bytes)
            .as_mut_ptr(),
        workspace: ws_ptr.as_mut_ptr(),
        workspace_bytes: ws_bytes,
        addend: addend.map_or(ptr::null(), |(rows, _)| {
            rows.byte_add((start as usize) * (hidden_size as usize) * 4)
                .as_ptr()
        }),
        addend_ready: addend.map_or(ptr::null_mut(), |(_, ready)| ready.raw()),
        num_tokens: count,
        num_global_experts: num_experts,
        num_local_experts: num_experts,
        top_k,
        hidden_size,
        intermediate_size: fq.inter_local,
        gate_code: fq.code_gate,
        up_code: fq.code_up,
        down_code: fq.code_down,
        gate_unit: fq.unit_gate,
        up_unit: fq.unit_up,
        down_unit: fq.unit_down,
        swiglu_limit,
        rot_in_gu: fq.rot_in_gu,
        act_mode: 0,
        input_dtype: OnecatDtype::ONECAT_DTYPE_FP16,
        output_dtype,
        is_decode: count <= 64,
        shared_gu_suh: fq.shared_gu_suh,
        shared_down_signs: fq.shared_down_signs,
        ids_i64: false,
        map_i64: false,
    };

    // Compute the exact maximum chunk fitting `ws_bytes` via binary search, then split
    // `num_tokens` evenly across the minimum number of chunks to avoid extra weight passes.
    let fits = |toks: i32| -> Result<bool> {
        Ok(fq.workspace_bytes(toks, hidden_size, top_k, num_experts)? <= ws_bytes)
    };
    let chunk = if fits(num_tokens)? {
        num_tokens
    } else {
        let mut lo = 1i32;
        let mut hi = num_tokens;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if fits(mid)? {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let n_chunks = (num_tokens + lo - 1) / lo;
        (num_tokens + n_chunks - 1) / n_chunks
    };

    let mut start = 0i32;
    while start < num_tokens {
        let count = (num_tokens - start).min(chunk);
        ops_moe::moe_fitq_forward(sess, &make_desc(start, count), stream)?;
        start += count;
    }
    Ok(())
}
