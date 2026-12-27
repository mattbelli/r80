// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Internal shared helpers & launchers for Fused MoE (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

#define ONECAT_QPN_MMA_8N8K4(C, A0, A1, B0, B1) \
  ::onecat::sm80::mma_m8n8k4_rc_arr((C), (A0), (A1), (B0), (B1))

namespace onecat::sm70::moe_detail {

static __device__ __forceinline__ half2 qpn_e8m0_to_half2(uint8_t b) {
  if (b == 255u) {
    return __half2half2(__ushort_as_half(0x7E00u));
  }
  const unsigned bits =
      (b == 0u) ? (1u << 22) : (static_cast<unsigned>(b) << 23);
  return __float2half2_rn(__uint_as_float(bits));
}

static __device__ __forceinline__ void qpn_dequant8_tm(uint32_t q, half2 sc2p,
                                                half2& o0, half2& o1, half2& o2,
                                                half2& o3) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpMant = 0x0E000E00u;
  const uint32_t v0 = ((q << 12) & kSign) | ((q << 9) & kExpMant);
  const uint32_t v1 = ((q << 8) & kSign) | ((q << 5) & kExpMant);
  const uint32_t v2 = ((q << 4) & kSign) | ((q << 1) & kExpMant);
  const uint32_t v3 = (q & kSign) | ((q >> 3) & kExpMant);
  o0 = __hmul2(*reinterpret_cast<const half2*>(&v0), sc2p);
  o1 = __hmul2(*reinterpret_cast<const half2*>(&v1), sc2p);
  o2 = __hmul2(*reinterpret_cast<const half2*>(&v2), sc2p);
  o3 = __hmul2(*reinterpret_cast<const half2*>(&v3), sc2p);
}

static __device__ __forceinline__ uint32_t qpn_permute_nibbles_even_odd(uint32_t w) {
  return (w & 0x0000000Fu) | ((w & 0x00000F00u) >> 4) |
         ((w & 0x000F0000u) >> 8) | ((w & 0x0F000000u) >> 12) |
         ((w & 0x000000F0u) << 12) | ((w & 0x0000F000u) << 8) |
         ((w & 0x00F00000u) << 4) | (w & 0xF0000000u);
}

// Native SM80 Ampere HMMA.16816 QPN helpers: dequant 16 E2M1 weights (`uint2`,
// loaded at `qpn_lane_for_m16n8k16(lane)`) and 4x4-transpose once across all
// M-tiles before issuing 2x mma.m16n8k16.f32.f16.f16.f32 per 8x32x16 tile.
static __device__ __forceinline__ void qpn_dequant16_transpose_sm80(
    uint2 q, half2 sc2, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7, int lane) {
  half2 b0, b1, b2, b3, b4, b5, b6, b7;
  qpn_dequant8_tm(q.x, sc2, b0, b1, b2, b3);
  qpn_dequant8_tm(q.y, sc2, b4, b5, b6, b7);
  w0 = *reinterpret_cast<const uint32_t*>(&b0);
  w1 = *reinterpret_cast<const uint32_t*>(&b1);
  w2 = *reinterpret_cast<const uint32_t*>(&b2);
  w3 = *reinterpret_cast<const uint32_t*>(&b3);
  w4 = *reinterpret_cast<const uint32_t*>(&b4);
  w5 = *reinterpret_cast<const uint32_t*>(&b5);
  w6 = *reinterpret_cast<const uint32_t*>(&b6);
  w7 = *reinterpret_cast<const uint32_t*>(&b7);
  ::onecat::sm80::transpose_4x4_u32(w0, w1, w2, w3, lane);
  ::onecat::sm80::transpose_4x4_u32(w4, w5, w6, w7, lane);
}

static __device__ __forceinline__ void qpn_mma_k16_sm80(
    float d[8], uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7, uint32_t ab0,
    uint32_t ab1) {
  ::onecat::sm80::mma_m16n8k16_f16_f32(d[0], d[1], d[2], d[3], w0, w1, w4, w5,
                                       ab0, ab1, d[0], d[1], d[2], d[3]);
  ::onecat::sm80::mma_m16n8k16_f16_f32(d[4], d[5], d[6], d[7], w2, w3, w6, w7,
                                       ab0, ab1, d[4], d[5], d[6], d[7]);
}

// Internal cross-TU host launchers (no cross-TU __global__ launches).
OnecatStatus launch_moe_count_experts(const int32_t* expert_ids,
                                      int32_t* counts, int total_slots,
                                      int num_experts, cudaStream_t cu_stream);

OnecatStatus launch_moe_scatter_slots(const int32_t* expert_ids,
                                      int32_t* cursors, int32_t* perm,
                                      int32_t* inv_perm, int total_slots,
                                      int num_experts, cudaStream_t cu_stream);

OnecatStatus launch_moe_qpn_decode_fused(
    const half* hidden, const uint8_t* w13_qcodes, const uint8_t* w13_qscales,
    const float* w13_gscales, const uint8_t* w2_qcodes,
    const uint8_t* w2_qscales, const float* w2_gscales,
    const int32_t* expert_ids, const float* expert_weights,
    const half* shared_fp16, OnecatEvent shared_done_ev, float* out_f32,
    uint8_t* ws, size_t ws_bytes, int M, int E, int top_k, int H, int I,
    float swiglu_limit, OnecatStream stream, cudaStream_t cu_stream);

OnecatStatus launch_moe_qpn_route_small_or_mid(
    const int32_t* expert_ids, int32_t* perm, int32_t* gids, int32_t* goff,
    int S, int E, int ngroups_max, cudaStream_t cu_stream);

OnecatStatus launch_moe_qpn_w13_k5120(
    const uint8_t* w13_qcodes, const uint8_t* w13_qscales,
    const float* w13_gscales, const half* hidden, const float* expert_weights,
    half* act_buf, const int32_t* perm, const int32_t* gids,
    const int32_t* goff, int I, int top_k, int ngroups_max, float swiglu_limit,
    cudaStream_t cu_stream);

OnecatStatus launch_v41_router_hmma_scores(
    const half* x_fp16, const half* w_fp16, const float* bias_fp32,
    float2* out_pairs, int32_t num_tokens, int32_t num_experts,
    int32_t hidden_size, cudaStream_t cu_stream);

}  // namespace onecat::sm70::moe_detail
