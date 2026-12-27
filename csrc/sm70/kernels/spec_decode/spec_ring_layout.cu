// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.3.1 — Inputs of one draft block over per-sequence context rings.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"

#include "onecat/ops_spec_decode.h"
#include "runtime/internal.hpp"

#include <climits>
#include <cstdint>

namespace {

__global__ __launch_bounds__(256, 4) void spec_ring_layout_kernel(OnecatSpecRingLayoutDesc d) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const int32_t t = static_cast<int32_t>(threadIdx.x);
  const int32_t ring = d.ring_blocks * d.block_size;
  const int32_t slot = d.state_slots[s];
  const int32_t anchor = d.anchor_positions[s];
  for (int32_t j = t; j < d.rows; j += 256) {
    const int32_t at = s * d.rows + j;
    d.out_words[at] = j == 0 ? d.anchor_words[s] : d.mask_word;
    d.out_positions[at] = anchor + j;
    d.out_kv_rows[at] = slot * ring + (anchor + j) % ring;
  }
  int32_t* const table = d.out_block_table + s * d.table_blocks;
  for (int32_t j = t; j < d.table_blocks; j += 256) {
    table[j] = slot * d.ring_blocks + j % d.ring_blocks;
  }
  if (t == 0) {
    d.out_seq_lens[s] = (anchor < ring ? anchor : ring + anchor % ring) + d.rows;
    d.out_query_starts[s] = s * d.rows;
    if (s + 1 == d.num_seqs) d.out_query_starts[s + 1] = (s + 1) * d.rows;
  }
}

__global__ __launch_bounds__(256, 4) void spec_ring_rows_kernel(
    const int32_t* __restrict__ token_to_seq, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ state_slots, int32_t* __restrict__ out_rows, int32_t num_tokens,
    int32_t ring_rows) {
  const int32_t t = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (t >= num_tokens) return;
  const int32_t s = token_to_seq[t];
  const int32_t slot = s < 0 ? -1 : state_slots[s];
  out_rows[t] = slot < 0 ? -1 : slot * ring_rows + positions[t] % ring_rows;
}

}  // namespace

extern "C" OnecatStatus onecat_spec_ring_layout(const OnecatSpecRingLayoutDesc* desc,
                                                OnecatStream stream) {
  if (desc != nullptr && desc->num_seqs == 0) return ONECAT_OK;
  const bool shaped = desc != nullptr && desc->num_seqs > 0 && desc->rows > 0 &&
                      desc->ring_blocks > 0 && desc->block_size > 0 && desc->table_blocks > 0;
  const int64_t ring = shaped ? static_cast<int64_t>(desc->ring_blocks) * desc->block_size : 0;
  if (!shaped || ring > INT_MAX / 4 || desc->rows > ring ||
      static_cast<int64_t>(desc->table_blocks) * desc->block_size < 2 * ring - 1 + desc->rows ||
      static_cast<int64_t>(desc->table_blocks) * desc->num_seqs > INT_MAX ||
      static_cast<int64_t>(desc->rows) * desc->num_seqs > INT_MAX || desc->state_slots == nullptr ||
      desc->anchor_positions == nullptr || desc->anchor_words == nullptr ||
      desc->out_words == nullptr || desc->out_positions == nullptr ||
      desc->out_kv_rows == nullptr || desc->out_seq_lens == nullptr ||
      desc->out_query_starts == nullptr || desc->out_block_table == nullptr) {
    onecat::detail::set_last_error("onecat_spec_ring_layout: invalid argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_spec_ring_layout");
  }
  spec_ring_layout_kernel<<<static_cast<unsigned int>(desc->num_seqs), 256, 0,
                            onecat::detail::unwrap_stream(stream)>>>(*desc);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_spec_ring_layout");
}

extern "C" OnecatStatus onecat_spec_ring_rows(const int32_t* token_to_seq,
                                              const int32_t* positions,
                                              const int32_t* state_slots, int32_t* out_rows,
                                              int32_t num_tokens, int32_t ring_rows,
                                              OnecatStream stream) {
  if (num_tokens == 0) return ONECAT_OK;
  if (num_tokens < 0 || num_tokens > INT_MAX - 255 || ring_rows <= 0 || token_to_seq == nullptr ||
      positions == nullptr || state_slots == nullptr || out_rows == nullptr) {
    onecat::detail::set_last_error("onecat_spec_ring_rows: invalid argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_spec_ring_rows");
  }
  spec_ring_rows_kernel<<<static_cast<unsigned int>((num_tokens + 255) / 256), 256, 0,
                          onecat::detail::unwrap_stream(stream)>>>(
      token_to_seq, positions, state_slots, out_rows, num_tokens, ring_rows);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_spec_ring_rows");
}
