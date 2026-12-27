// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: helpers shared by the INT8 indexer scorers (mla_indexer_v4.cu,
// mla_indexer_h8.cu, mla_indexer_q8.cu).
#pragma once

#include "mla_common.cuh"

namespace onecat {
namespace sm80 {

inline constexpr int32_t kIndexH8Heads = 8;

/// Mode A scores of an 8-head indexer with flat queries. Needs a power-of-two page of at least 16 keys, a
/// power-of-two DCP size and the compacted block lists. Does not write the per-block maxima.
void launch_index_score_h8(const OnecatMlaIndexInt8Desc& desc, cudaStream_t stream);

inline constexpr int32_t kIndexQ8Layout = 2, kIndexQ8Heads = 32;

/// Mode A scores with INT8 queries, 32 heads, one rank and one scale per key row (`q_is_ag_layout` = 2). Needs a
/// power-of-two page of at least 16 keys and the compacted block lists. Does not write the per-block maxima.
void launch_index_score_q8(const OnecatMlaIndexInt8Desc& desc, cudaStream_t stream);

}  // namespace sm80
}  // namespace onecat

static __host__ __device__ __forceinline__ int32_t idx_dcp_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
}

static __device__ __forceinline__ int32_t idx_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if (dcp_mask == 0) return vb;
  if (dcp_mask > 0) {
    return ((vb & dcp_mask) == dcp_rank) ? (vb >> dcp_shift) : -1;
  }
  const int32_t ds = -dcp_mask;
  const int32_t pb = vb / ds;
  return ((vb - pb * ds) == dcp_rank) ? pb : -1;
}

static __device__ __forceinline__ uint4 idx_dequant_i8x8_to_h2x4(uint2 raw8,
                                                                 float scale) {
  const int32_t w0 = static_cast<int32_t>(raw8.x), w1 = static_cast<int32_t>(raw8.y);
  const half2 h0 = __floats2half2_rn(float(int8_t(w0 & 0xFF)) * scale, float(int8_t((w0 >> 8) & 0xFF)) * scale);
  const half2 h1 = __floats2half2_rn(float(int8_t((w0 >> 16) & 0xFF)) * scale, float(int8_t((w0 >> 24) & 0xFF)) * scale);
  const half2 h2 = __floats2half2_rn(float(int8_t(w1 & 0xFF)) * scale, float(int8_t((w1 >> 8) & 0xFF)) * scale);
  const half2 h3 = __floats2half2_rn(float(int8_t((w1 >> 16) & 0xFF)) * scale, float(int8_t((w1 >> 24) & 0xFF)) * scale);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

/// Scales that FP16 holds without loss of precision (see `idx_dequant_i8x8_in_range`).
static __device__ __forceinline__ bool idx_scale_fits_fp16(float scale) {
  const float asc = fabsf(scale);
  return asc >= 1e-4f && asc <= 511.75f;
}

static __device__ __forceinline__ uint4 idx_dequant_i8x8_in_range(uint2 raw8, float scale) {
  const uint32_t u0 = raw8.x ^ 0x80808080u, u1 = raw8.y ^ 0x80808080u, exp1024 = 0x64006400u;
  uint32_t p0, p1, p2, p3;
  asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp1024));
  asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp1024));
  asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp1024));
  asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp1024));
  const half2 bias = __half2half2(__ushort_as_half(0xE480u)), sc2 = __float2half2_rn(scale);
  const half2 h0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p0), bias), sc2);
  const half2 h1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p1), bias), sc2);
  const half2 h2 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p2), bias), sc2);
  const half2 h3 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p3), bias), sc2);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

static __device__ __forceinline__ uint4 idx_dequant_i8x8_fast(uint2 raw8, float scale) {
  return idx_scale_fits_fp16(scale) ? idx_dequant_i8x8_in_range(raw8, scale)
                                    : idx_dequant_i8x8_to_h2x4(raw8, scale);
}

static __device__ __forceinline__ __half idx_neg_inf_half() {
  return __ushort_as_half(0xFC00u);
}
