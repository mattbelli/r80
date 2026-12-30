// SPDX-License-Identifier: Apache-2.0
// r80 — Helpers of onecat/ops_dspark_i8.h on sm_70: the trimmed drafter input. The INT8 Markov head
// needs m16n8k32 of sm_80; callers see ONECAT_ERR_UNSUPPORTED and keep to the BF16 head.

#include "onecat/ops_dspark_i8.h"
#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

__global__ __launch_bounds__(128, 4) void v41_dspark_compact_meta_kernel(
    const int32_t* __restrict__ tokens_in,
    const int32_t* __restrict__ positions_in,
    int32_t* __restrict__ tokens_out, int32_t* __restrict__ positions_out,
    int32_t batch_size, int32_t src_blk, int32_t dst_blk) {
  const int32_t total = batch_size * dst_blk;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total;
       idx += static_cast<int32_t>(blockDim.x)) {
    const int32_t s = idx / dst_blk;
    const int32_t j = idx - s * dst_blk;
    const int32_t src_idx = s * src_blk + j;
    tokens_out[idx] = __ldg(tokens_in + src_idx);
    positions_out[idx] = __ldg(positions_in + src_idx);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_spec_dspark_compact_meta(
    const int32_t* tokens_in, const int32_t* positions_in,
    int32_t* tokens_out, int32_t* positions_out, int32_t batch_size,
    int32_t src_blk, int32_t dst_blk, OnecatStream stream) {
  constexpr const char* kWhat = "onecat_spec_dspark_compact_meta";
  if (batch_size == 0) return ONECAT_OK;
  if (!tokens_in || !positions_in || !tokens_out || !positions_out ||
      batch_size < 0 || src_blk <= 0 || dst_blk <= 0 || dst_blk > src_blk) {
    onecat::detail::set_last_error("%s: invalid arg", kWhat);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, kWhat);
  }
  v41_dspark_compact_meta_kernel<<<1, 128, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      tokens_in, positions_in, tokens_out, positions_out, batch_size, src_blk,
      dst_blk);
  return onecat::detail::check_cuda(cudaGetLastError(), kWhat);
}

extern "C" OnecatStatus onecat_spec_markov_quant_head_i8(const void*, void*, float*, int32_t,
                                                         int32_t, OnecatStream) {
  onecat::detail::set_last_error("onecat_spec_markov_quant_head_i8: requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_spec_markov_multi_step_i8(const OnecatSpecMarkovDesc*, const void*,
                                                         const float*, OnecatStream) {
  onecat::detail::set_last_error("onecat_spec_markov_multi_step_i8: requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}
