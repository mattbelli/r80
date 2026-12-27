// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: launch interface of the 32-head token-sparse MQA kernel for SM80.
#pragma once

#include "dcp_hmma_common.cuh"

namespace onecat::dcp_detail {

/// Where one launch writes. With `splits` > 1 every token gets that many CTAs, and they write FP32 partials
/// [token][head][split] for the Split-K reduction instead of the final output.
struct TokenSparseOut {
  uint8_t* out;
  uint8_t* lse;
  float* split_o;
  float* split_lse;
  int64_t out_stride;
  int64_t lse_stride;
  int32_t splits;
};

/// True if the kernel can serve this call: 32 query heads over all rank groups, one KV head, INT8 KV, 16-byte
/// aligned tensors.
bool token_sparse_h32_fits(const OnecatDcpTokenSparseMqaDesc& desc, int32_t num_q_groups, int64_t out_stride);

/// CTAs per token that suit the call. The caller may lower it, but not below `token_sparse_h32_min_splits`.
int32_t token_sparse_h32_splits(const OnecatDcpTokenSparseMqaDesc& desc);
int32_t token_sparse_h32_min_splits(const OnecatDcpTokenSparseMqaDesc& desc);

OnecatStatus launch_token_sparse_h32(const OnecatDcpTokenSparseMqaDesc& desc, const TokenSparseOut& out, int dev,
                                     cudaStream_t stream);

}  // namespace onecat::dcp_detail
