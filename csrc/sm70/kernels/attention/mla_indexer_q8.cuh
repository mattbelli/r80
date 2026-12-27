// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: 32-head DSA indexer scorer with INT8 queries for SM70 (Mode A, one rank).
#pragma once

#include "mla_common.cuh"

namespace onecat {
namespace sm70 {

inline constexpr int32_t kIndexQ8Layout = 2, kIndexQ8Heads = 32;

/// Mode A scores with INT8 queries, 32 heads, one rank and one scale per key row (`q_is_ag_layout` = 2). Needs a
/// power-of-two page of at least 16 keys and the compacted block lists. Does not write the per-block maxima.
void launch_index_score_q8(const OnecatMlaIndexInt8Desc& desc, cudaStream_t stream);

}  // namespace sm70
}  // namespace onecat
