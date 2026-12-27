// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — SM80 loads of data that a step reads once.
//
// A pass streams more weights than the L2 cache holds. With this hint they are the first to leave it
// again, so the code of small kernels, their tables and the hidden states stay.
#pragma once

#include <cstdint>

namespace onecat::sm80 {

__device__ __forceinline__ uint64_t leaves_first() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

// 16 bytes to shared memory, past the L1 cache.
__device__ __forceinline__ void copy16_once(uint32_t to, const void* from) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(to), "l"(from), "l"(leaves_first())
               : "memory");
}

}  // namespace onecat::sm80
