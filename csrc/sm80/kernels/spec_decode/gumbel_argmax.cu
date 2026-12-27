// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Full-vocabulary sampling for a vocabulary-sharded output head.
//   Gumbel-max (gumbel_noise.cuh). The maximum of the maxima of all shards is the global
//   maximum, so each rank only sends one (value, word) pair per row instead of its scores.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"

#include "gumbel_noise.cuh"
#include "onecat/ops_spec_decode.h"
#include "runtime/internal.hpp"

#include <climits>
#include <cstdint>

namespace {

__device__ __forceinline__ bool better(float v, int32_t id, float best, int32_t best_id) {
  return v > best || (v == best && id < best_id);
}

__global__ __launch_bounds__(512, 2) void local_gumbel_argmax_fp16_kernel(
    const __half* __restrict__ logits, const float* __restrict__ temperatures,
    const uint64_t* __restrict__ seeds, const int32_t* __restrict__ positions,
    int32_t rows_per_seq, float* __restrict__ out_max_vals, int32_t* __restrict__ out_max_ids,
    int32_t local_vocab_size, int32_t vocab_offset) {
  __shared__ float s_val[16];
  __shared__ int32_t s_id[16];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const __half* const scores = logits + static_cast<int64_t>(row) * local_vocab_size;

  const int32_t seq = row / rows_per_seq;
  const onecat::sm80::DrawKey key =
      onecat::sm80::draw_key(seeds[seq], positions[row], temperatures[seq]);
  const bool draws = key.scale > 0.0f;

  float best = -INFINITY;
  int32_t best_id = INT_MAX;
  const int32_t end = vocab_offset + local_vocab_size;
  for (int32_t four = (vocab_offset >> 2) + tid; (four << 2) < end; four += 512) {
    const uint4 r = draws ? onecat::sm80::draw_bits(key, static_cast<uint32_t>(four)) : uint4{};
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t id = (four << 2) + j;
      if (id >= vocab_offset && id < end) {
        const uint32_t bits = j == 0 ? r.x : (j == 1 ? r.y : (j == 2 ? r.z : r.w));
        const float score = __half2float(scores[id - vocab_offset]);
        const float v = draws ? score * key.scale + onecat::sm80::gumbel(bits) : score;
        if (better(v, id, best, best_id)) {  // false for NaN
          best = v;
          best_id = id;
        }
      }
    }
  }

  const int32_t lane = tid & 31;
#pragma unroll
  for (int32_t d = 16; d > 0; d >>= 1) {
    const float v = __shfl_xor_sync(0xFFFFFFFFu, best, d);
    const int32_t id = __shfl_xor_sync(0xFFFFFFFFu, best_id, d);
    if (better(v, id, best, best_id)) {
      best = v;
      best_id = id;
    }
  }
  if (lane == 0) {
    s_val[tid >> 5] = best;
    s_id[tid >> 5] = best_id;
  }
  __syncthreads();
  if (tid == 0) {
    for (int32_t w = 1; w < 16; ++w) {
      if (better(s_val[w], s_id[w], best, best_id)) {
        best = s_val[w];
        best_id = s_id[w];
      }
    }
    out_max_vals[row] = best;
    out_max_ids[row] = best_id == INT_MAX ? vocab_offset : best_id;
  }
}

}  // namespace

extern "C" OnecatStatus onecat_local_gumbel_argmax_fp16(
    const void* logits, const float* temperatures, const uint64_t* seeds,
    const int32_t* positions, int32_t rows_per_seq, float* out_max_vals, int32_t* out_max_ids,
    int32_t batch_size, int32_t local_vocab_size, int32_t vocab_offset, OnecatStream stream) {
  if (batch_size == 0) return ONECAT_OK;
  if (batch_size < 0 || rows_per_seq <= 0 || positions == nullptr || local_vocab_size <= 0 || vocab_offset < 0 ||
      vocab_offset > INT_MAX - 2052 - local_vocab_size || logits == nullptr ||
      temperatures == nullptr || seeds == nullptr || out_max_vals == nullptr ||
      out_max_ids == nullptr) {
    onecat::detail::set_last_error("onecat_local_gumbel_argmax_fp16: invalid argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_local_gumbel_argmax_fp16");
  }
  local_gumbel_argmax_fp16_kernel<<<static_cast<unsigned int>(batch_size), 512, 0,
                                    onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(logits), temperatures, seeds, positions, rows_per_seq,
      out_max_vals, out_max_ids, local_vocab_size, vocab_offset);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_local_gumbel_argmax_fp16");
}
