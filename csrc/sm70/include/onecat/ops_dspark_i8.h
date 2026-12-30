// SPDX-License-Identifier: Apache-2.0
// r80 — L2 Speculative Decoding: Exact Full-Vocab INT8 Markov & Trimmed-Block Meta Helpers (SM80).
// Standalone C ABI header (keeps ops.h untouched for fast incremental builds).
#pragma once

#include "onecat/ops_spec_decode.h"

#ifdef __cplusplus
extern "C" {
#endif

// Row-wise symmetric INT8 quantization of [num_rows, 256] BF16 markov_head weights.
OnecatStatus onecat_spec_markov_quant_head_i8(
    const void* head_bf16, void* out_head_i8, float* out_head_scales,
    int32_t num_rows, int32_t rank_dim, OnecatStream stream);

// Compacts [batch_size, src_blk] draft tokens & positions into [batch_size, dst_blk]
// in a single 1-CTA CUDA-Graph-safe launch (used for bit-exact eff_blk=5 trimming).
OnecatStatus onecat_spec_dspark_compact_meta(
    const int32_t* tokens_in, const int32_t* positions_in,
    int32_t* tokens_out, int32_t* positions_out, int32_t batch_size,
    int32_t src_blk, int32_t dst_blk, OnecatStream stream);

// Exact full-vocab INT8 TensorCore (m16n8k32.s8 / __dp4a) multi-step Markov transition
// with exact Gumbel upper-bound skip (gumbel(u32) <= 22.88) and 1-hop P2P-LL top-1 exchange.
// num_seqs == 0 acts as an explicit per-device CUDA module preload hook.
OnecatStatus onecat_spec_markov_multi_step_i8(
    const OnecatSpecMarkovDesc* desc, const void* markov_head_i8,
    const float* markov_head_scales, OnecatStream stream);

#ifdef __cplusplus
}
#endif
