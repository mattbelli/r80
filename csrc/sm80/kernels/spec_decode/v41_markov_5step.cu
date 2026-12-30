// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Speculative Decoding: Zero-Barrier Split-Step
// 5-Step Markov Rank-256 Transition + 1-CTA Inline NVLink P2P-LL TP4 Argmax.
// SILICON HYGIENE: Zero libtorch, zero getenv(), lmem == 0, <= 128 regs, AOT sm_70.

#include "gumbel_noise.cuh"
#include "comm/comm_internal.hpp"
#include "../common/sm80_mma_compat.cuh"
#include "onecat/comm.h"
#include "onecat/ops_dspark_i8.h"
#include "onecat/ops_spec_decode.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int32_t kMkMaxCtas = 120;
constexpr int32_t kMkMaxR = 16;
constexpr int32_t kTop1MaxRows = 512;
constexpr size_t kTop1SlotStrideU4 = 4u * static_cast<size_t>(kTop1MaxRows);
constexpr size_t kMkStateMinBytes =
    (32u + 2u * static_cast<size_t>(kMkMaxR) * static_cast<size_t>(kMkMaxCtas)) *
    sizeof(uint32_t);

struct Tp4Top1BufsPod {
  int32_t world_size;
  int32_t rank;
  int32_t device_id;
  uint4* top1[4];
  uint32_t* top1_seq;
};

struct MkTop1Peers {
  uint4* buf_self;
  uint4* buf_p0;
  uint4* buf_p1;
  uint4* buf_p2;
  uint32_t* seq_ptr;
  int32_t world_size;
  int32_t rank;
  int32_t has_p2p;
};

__device__ __forceinline__ int32_t mk_ld_vol_i32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void mk_st_vol_i32(int32_t* p, int32_t v) {
  asm volatile("st.volatile.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t mk_ld_vol_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void mk_st_vol_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void mk_st_vol_u4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 mk_ld_vol_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ uint2 mk_poll_top1_peer(const uint4* ptr,
                                                   uint32_t tag) {
  uint4 pv;
  const long long t0 = clock64();
  unsigned iter = 0u;
  do {
    pv = mk_ld_vol_u4(ptr);
    if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 45000000000LL)) {
      __trap();
    }
  } while (pv.y != tag || pv.w != tag);
  return make_uint2(pv.x, pv.z);
}

struct MkDraws {
  const float* temperatures;  // null: argmax
  const uint64_t* seeds;
  const int32_t* positions;
};

__device__ __forceinline__ float mk_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float mk_dot8_f32(float w0, float w1, float w2,
                                             float w3, float w4, float w5,
                                             float w6, float w7,
                                             const float* emb_row) {
  float dot = 0.0f;
  dot = fmaf(w0, emb_row[0], dot);
  dot = fmaf(w1, emb_row[1], dot);
  dot = fmaf(w2, emb_row[2], dot);
  dot = fmaf(w3, emb_row[3], dot);
  dot = fmaf(w4, emb_row[4], dot);
  dot = fmaf(w5, emb_row[5], dot);
  dot = fmaf(w6, emb_row[6], dot);
  dot = fmaf(w7, emb_row[7], dot);
  return mk_warp_sum(dot);
}

// Zero-grid-barrier per-step vocab scan (full sm_count CTAs x 512 thr = 16
// warps/CTA). Each CTA independently scans its vocab slice and writes local
// top-1 to (ws_val, ws_idx), then exits:
//   - R_FIXED == 1: bandwidth-optimal scalar FP32 dot (16 warps/CTA).
//   - R_FIXED in {2, 4, 8} & R_FIXED == 0 (9..16 seqs): native SM80 BF16
//     TensorCore `mma.m16n8k16.bf16` (16 vocab rows x 8/16 seqs / warp),
//     loading raw BF16 weights ONCE with zero BF16->FP16 precision loss!
template <int R_FIXED>
__global__ __launch_bounds__(512, 2) void v41_markov_scan_step_kernel(
    const __half* __restrict__ base_logits_fp16,
    const __half* __restrict__ markov_embed_fp16,
    const uint16_t* __restrict__ markov_head_bf16,
    const int32_t* __restrict__ anchor_tokens,
    const int32_t* __restrict__ prev_tok, float* __restrict__ ws_val,
    int32_t* __restrict__ ws_idx, int32_t num_seqs, int32_t block_size,
    int32_t step, int32_t local_vocab, int32_t full_vocab, int32_t vocab_start,
    int32_t num_ctas, MkDraws draws) {
  using onecat::sm80::DrawKey;
  constexpr int kWarps = 16;
  __shared__ DrawKey s_draw[(R_FIXED > 0) ? R_FIXED : kMkMaxR];
  __shared__ union {
    float f[(R_FIXED == 1) ? 1 : 1][32 * 9];
    __align__(16) uint16_t bf[(R_FIXED == 1) ? 1 : ((R_FIXED > 0) ? R_FIXED : kMkMaxR)][264];
  } s_emb;
  __shared__ int32_t s_tok[kMkMaxR];
  __shared__ float s_wval[kWarps][(R_FIXED > 0) ? R_FIXED : kMkMaxR];
  __shared__ int32_t s_wid[kWarps][(R_FIXED > 0) ? R_FIXED : kMkMaxR];

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int emb_store_idx = tid + (tid >> 3);  // stride-9 bank-free layout
  const int emb_base = lane * 9;

  // Align CTA partition boundaries to even vocab indices.
  const int32_t v0 =
      (cta == 0)
          ? 0
          : (static_cast<int32_t>((static_cast<int64_t>(cta) * local_vocab) /
                                  num_ctas) &
             ~1);
  const int32_t v1 =
      (cta + 1 == num_ctas)
          ? local_vocab
          : (static_cast<int32_t>(
                 (static_cast<int64_t>(cta + 1) * local_vocab) / num_ctas) &
             ~1);
  const int64_t seq_logit_stride =
      static_cast<int64_t>(block_size) * local_vocab;

  {
    // 1. Load R embedding rows [R, 256] into SMEM (converted once to BF16 for R!=1).
    if (tid < num_seqs) {
      int32_t tok = (step == 0) ? __ldg(anchor_tokens + tid)
                                : mk_ld_vol_i32(prev_tok + tid);
      if (tok < 0 || tok >= full_vocab) tok = 0;
      s_tok[tid] = tok;
      s_draw[tid] = draws.temperatures == nullptr
                        ? DrawKey{}
                        : onecat::sm80::draw_key(draws.seeds[tid], draws.positions[tid] + step,
                                                 draws.temperatures[tid]);
    }
    __syncthreads();

    if constexpr (R_FIXED == 1) {
      if (tid < 256) {
        s_emb.f[0][emb_store_idx] = __half2float(
            __ldg(markov_embed_fp16 + static_cast<int64_t>(s_tok[0]) * 256 + tid));
      }
    } else {
      const int total_u4 = num_seqs * 32;  // 32 uint4 = 256 halfs per seq
      for (int idx = tid; idx < total_u4; idx += 512) {
        const int r = idx >> 5;
        const int c8 = (idx & 31) * 8;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(markov_embed_fp16) +
            static_cast<int64_t>(s_tok[r]) * 256 + c8));
        auto h2_to_bf2_u32 = [](uint32_t h2u) -> uint32_t {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2u));
          const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
          return *reinterpret_cast<const uint32_t*>(&b);
        };
        *reinterpret_cast<uint4*>(&s_emb.bf[r][c8]) =
            make_uint4(h2_to_bf2_u32(raw.x), h2_to_bf2_u32(raw.y),
                       h2_to_bf2_u32(raw.z), h2_to_bf2_u32(raw.w));
      }
    }
    __syncthreads();

    // 2. Scan vocab slice [v0, v1), loading BF16 weights ONCE across all R seqs.
    const __half* step_logits =
        base_logits_fp16 + static_cast<int64_t>(step) * local_vocab;

    if constexpr (R_FIXED == 1) {
      const DrawKey key = s_draw[0];
      float noise = 0.0f;
      float bv0 = -INFINITY;
      int32_t bi0 = INT_MAX;
      int turn = 0;  // The lane that keeps this word: each lane makes noise for its own.
      for (int32_t v = v0 + warp; v < v1; v += kWarps, turn = (turn + 1) & 31) {
        if (turn == 0 && key.scale > 0.0f) {
          noise = onecat::sm80::word_noise(key, vocab_start + v + lane * kWarps);
        }
        const uint4 wraw = __ldcs(
            reinterpret_cast<const uint4*>(
                markov_head_bf16 + static_cast<int64_t>(v) * 256) +
            lane);
        const float w0 = __uint_as_float((wraw.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((wraw.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);
        const float w4 = __uint_as_float((wraw.z & 0xFFFFu) << 16);
        const float w5 = __uint_as_float(wraw.z & 0xFFFF0000u);
        const float w6 = __uint_as_float((wraw.w & 0xFFFFu) << 16);
        const float w7 = __uint_as_float(wraw.w & 0xFFFF0000u);
        const float dot =
            mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[0][emb_base]);
        if (lane == turn) {
          const int32_t gid = vocab_start + v;
          float sc = __half2float(__ldg(step_logits + v)) + dot;
          if (key.scale > 0.0f) sc = sc * key.scale + noise;
          if (sc > bv0 || (sc == bv0 && gid < bi0)) {
            bv0 = sc;
            bi0 = gid;
          }
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
        if (ov > bv0 || (ov == bv0 && oi < bi0)) {
          bv0 = ov;
          bi0 = oi;
        }
      }
      if (lane == 0) {
        s_wval[warp][0] = bv0;
        s_wid[warp][0] = bi0;
      }
    } else {
      // Native SM80 BF16 TensorCore m16n8k16: 16 vocab rows x 8 (or 16) seqs/warp!
      const int g_lane = lane >> 2;
      const int t_lane = lane & 3;
      const int r_even = t_lane * 2;
      const int r_odd = r_even + 1;
      float bv0 = -INFINITY, bv1 = -INFINITY;
      int32_t bi0 = INT_MAX, bi1 = INT_MAX;
      float bv2 = -INFINITY, bv3 = -INFINITY;
      int32_t bi2 = INT_MAX, bi3 = INT_MAX;

      auto upd_one = [&](int r_seq, int32_t v_idx, float dot, float& bv,
                         int32_t& bi) {
        if (v_idx < v1) {
          float sc =
              __half2float(__ldg(step_logits +
                                 static_cast<int64_t>(r_seq) * seq_logit_stride +
                                 v_idx)) +
              dot;
          const int32_t gid = vocab_start + v_idx;
          const DrawKey key = s_draw[r_seq];
          if (key.scale > 0.0f) sc = sc * key.scale + onecat::sm80::word_noise(key, gid);
          if (sc > bv || (sc == bv && gid < bi)) {
            bv = sc;
            bi = gid;
          }
        }
      };

      for (int32_t v_blk = v0 + warp * 16; v_blk < v1; v_blk += kWarps * 16) {
        const int32_t vr0 = (v_blk + g_lane < v1) ? (v_blk + g_lane) : (v1 - 1);
        const int32_t vr1 =
            (v_blk + g_lane + 8 < v1) ? (v_blk + g_lane + 8) : (v1 - 1);
        const uint16_t* const w_row0 =
            markov_head_bf16 + static_cast<int64_t>(vr0) * 256;
        const uint16_t* const w_row1 =
            markov_head_bf16 + static_cast<int64_t>(vr1) * 256;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
          const int k_off = ks * 32;
          uint4 w0 = __ldcs(
              reinterpret_cast<const uint4*>(w_row0 + k_off + t_lane * 8));
          uint4 w1 = __ldcs(
              reinterpret_cast<const uint4*>(w_row1 + k_off + t_lane * 8));
          ::onecat::sm80::transpose_4x4_u32(w0.x, w0.y, w0.z, w0.w, lane);
          ::onecat::sm80::transpose_4x4_u32(w1.x, w1.y, w1.z, w1.w, lane);

          uint32_t b0_lo = 0u, b1_lo = 0u, b0_hi = 0u, b1_hi = 0u;
          if (g_lane < num_seqs) {
            b0_lo = *reinterpret_cast<const uint32_t*>(
                &s_emb.bf[g_lane][k_off + t_lane * 2]);
            b1_lo = *reinterpret_cast<const uint32_t*>(
                &s_emb.bf[g_lane][k_off + 8 + t_lane * 2]);
            b0_hi = *reinterpret_cast<const uint32_t*>(
                &s_emb.bf[g_lane][k_off + 16 + t_lane * 2]);
            b1_hi = *reinterpret_cast<const uint32_t*>(
                &s_emb.bf[g_lane][k_off + 24 + t_lane * 2]);
          }
          ::onecat::sm80::mma_m16n8k16_bf16_f32(
              d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, b0_lo, b1_lo, d0, d1, d2,
              d3);
          ::onecat::sm80::mma_m16n8k16_bf16_f32(
              d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, b0_hi, b1_hi, d0, d1, d2,
              d3);
          if constexpr (R_FIXED == 0) {
            uint32_t c0_lo = 0u, c1_lo = 0u, c0_hi = 0u, c1_hi = 0u;
            if ((g_lane + 8) < num_seqs) {
              c0_lo = *reinterpret_cast<const uint32_t*>(
                  &s_emb.bf[g_lane + 8][k_off + t_lane * 2]);
              c1_lo = *reinterpret_cast<const uint32_t*>(
                  &s_emb.bf[g_lane + 8][k_off + 8 + t_lane * 2]);
              c0_hi = *reinterpret_cast<const uint32_t*>(
                  &s_emb.bf[g_lane + 8][k_off + 16 + t_lane * 2]);
              c1_hi = *reinterpret_cast<const uint32_t*>(
                  &s_emb.bf[g_lane + 8][k_off + 24 + t_lane * 2]);
            }
            ::onecat::sm80::mma_m16n8k16_bf16_f32(
                e0, e1, e2, e3, w0.x, w1.x, w0.y, w1.y, c0_lo, c1_lo, e0, e1,
                e2, e3);
            ::onecat::sm80::mma_m16n8k16_bf16_f32(
                e0, e1, e2, e3, w0.z, w1.z, w0.w, w1.w, c0_hi, c1_hi, e0, e1,
                e2, e3);
          }
        }
        if (r_even < num_seqs) {
          upd_one(r_even, v_blk + g_lane, d0, bv0, bi0);
          upd_one(r_even, v_blk + g_lane + 8, d2, bv0, bi0);
        }
        if (r_odd < num_seqs) {
          upd_one(r_odd, v_blk + g_lane, d1, bv1, bi1);
          upd_one(r_odd, v_blk + g_lane + 8, d3, bv1, bi1);
        }
        if constexpr (R_FIXED == 0) {
          if (r_even + 8 < num_seqs) {
            upd_one(r_even + 8, v_blk + g_lane, e0, bv2, bi2);
            upd_one(r_even + 8, v_blk + g_lane + 8, e2, bv2, bi2);
          }
          if (r_odd + 8 < num_seqs) {
            upd_one(r_odd + 8, v_blk + g_lane, e1, bv3, bi3);
            upd_one(r_odd + 8, v_blk + g_lane + 8, e3, bv3, bi3);
          }
        }
      }

      // Reduce argmax across the 8 lanes g_lane in 0..7 sharing each t_lane.
      auto reduce_g8 = [](float& bv, int32_t& bi) {
#pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
      };
      reduce_g8(bv0, bi0);
      reduce_g8(bv1, bi1);
      if constexpr (R_FIXED == 0) {
        reduce_g8(bv2, bi2);
        reduce_g8(bv3, bi3);
      }
      if (g_lane == 0) {
        if (r_even < ((R_FIXED > 0) ? R_FIXED : num_seqs)) {
          s_wval[warp][r_even] = bv0;
          s_wid[warp][r_even] = bi0;
        }
        if (r_odd < ((R_FIXED > 0) ? R_FIXED : num_seqs)) {
          s_wval[warp][r_odd] = bv1;
          s_wid[warp][r_odd] = bi1;
        }
        if constexpr (R_FIXED == 0) {
          if (r_even + 8 < num_seqs) {
            s_wval[warp][r_even + 8] = bv2;
            s_wid[warp][r_even + 8] = bi2;
          }
          if (r_odd + 8 < num_seqs) {
            s_wval[warp][r_odd + 8] = bv3;
            s_wid[warp][r_odd + 8] = bi3;
          }
        }
      }
    }
    __syncthreads();

    // 3. Reduce 16 warps -> per-CTA workspace.
    if (tid < num_seqs) {
      const int r = tid;
      float mv = -INFINITY;
      int32_t mid = INT_MAX;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float v = s_wval[w][r];
        const int32_t id = s_wid[w][r];
        if (v > mv || (v == mv && id < mid)) {
          mv = v;
          mid = id;
        }
      }
      ws_val[r * kMkMaxCtas + cta] = mv;
      ws_idx[r * kMkMaxCtas + cta] = mid;
    }
  }
}

// Single-CTA (1 x 512 thr = 16 warps) step reducer + 1-hop NVLink/PCIe P2P-LL
// top-1 exchange (W in {1, 2, 3, 4}). Runs immediately after
// `v41_markov_scan_step_kernel` on the same stream (zero inter-CTA grid
// barrier, 100% CUDA Graph safe).
template <int W>
__global__ __launch_bounds__(512, 1) void v41_markov_reduce_step_kernel(
    const float* __restrict__ ws_val, const int32_t* __restrict__ ws_idx,
    int32_t* __restrict__ draft_out, int32_t* __restrict__ prev_tok,
    MkTop1Peers peers, int32_t num_seqs, int32_t block_size, int32_t step,
    int32_t full_vocab, int32_t num_ctas) {
  static_assert(W >= 1 && W <= 4);
  constexpr int kWarps = 16;
  __shared__ float s_own_v[kMkMaxR];
  __shared__ int32_t s_own_i[kMkMaxR];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  uint32_t tag = 0u;
  if constexpr (W > 1) {
    tag = mk_ld_vol_u32(peers.seq_ptr) + 1u;
    if (tag == 0u) tag = 4u;
  }
  const size_t slot_off = static_cast<size_t>(tag & 3u) * kTop1SlotStrideU4;

  for (int r = warp; r < num_seqs; r += kWarps) {
    float bv = -INFINITY;
    int32_t bi = INT_MAX;
    for (int c = lane; c < num_ctas; c += 32) {
      const float v = __ldcg(ws_val + r * kMkMaxCtas + c);
      const int32_t id = __ldcg(ws_idx + r * kMkMaxCtas + c);
      if (v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      if constexpr (W > 1) {
        const uint4 pkt = make_uint4(__float_as_uint(bv), tag,
                                     static_cast<uint32_t>(bi), tag);
        const size_t own_idx =
            slot_off + static_cast<size_t>(peers.rank) * kTop1MaxRows +
            static_cast<size_t>(r);
        mk_st_vol_u4(peers.buf_p0 + own_idx, pkt);
        if constexpr (W >= 3) {
          mk_st_vol_u4(peers.buf_p1 + own_idx, pkt);
        }
        if constexpr (W == 4) {
          mk_st_vol_u4(peers.buf_p2 + own_idx, pkt);
        }
        s_own_v[r] = bv;
        s_own_i[r] = bi;
      } else {
        const int32_t winner = (bi == INT_MAX) ? 0 : bi;
        draft_out[r * block_size + step] = winner;
        const int32_t clamped =
            (winner < 0 || winner >= full_vocab) ? 0 : winner;
        mk_st_vol_i32(prev_tok + r, clamped);
      }
    }
  }
  if constexpr (W > 1) {
    __threadfence_system();
    __syncthreads();

    if (tid < num_seqs) {
      const int r = tid;
      const int rk = peers.rank;
      const uint2 own_pk = make_uint2(__float_as_uint(s_own_v[r]),
                                      static_cast<uint32_t>(s_own_i[r]));
      const uint4* const base_self = peers.buf_self + slot_off + r;
      const uint2 r0 =
          (rk == 0) ? own_pk
                    : mk_poll_top1_peer(base_self + 0 * kTop1MaxRows, tag);
      const uint2 r1 =
          (rk == 1) ? own_pk
                    : mk_poll_top1_peer(base_self + 1 * kTop1MaxRows, tag);

      float gv = __uint_as_float(r0.x);
      int32_t gi = static_cast<int32_t>(r0.y);
      const float v1r = __uint_as_float(r1.x);
      const int32_t i1r = static_cast<int32_t>(r1.y);
      if (v1r > gv || (v1r == gv && i1r < gi)) {
        gv = v1r;
        gi = i1r;
      }
      if constexpr (W >= 3) {
        const uint2 r2 =
            (rk == 2) ? own_pk
                      : mk_poll_top1_peer(base_self + 2 * kTop1MaxRows, tag);
        const float v2r = __uint_as_float(r2.x);
        const int32_t i2r = static_cast<int32_t>(r2.y);
        if (v2r > gv || (v2r == gv && i2r < gi)) {
          gv = v2r;
          gi = i2r;
        }
      }
      if constexpr (W == 4) {
        const uint2 r3 =
            (rk == 3) ? own_pk
                      : mk_poll_top1_peer(base_self + 3 * kTop1MaxRows, tag);
        const float v3r = __uint_as_float(r3.x);
        const int32_t i3r = static_cast<int32_t>(r3.y);
        if (v3r > gv || (v3r == gv && i3r < gi)) {
          gv = v3r;
          gi = i3r;
        }
      }
      const int32_t winner = (gi == INT_MAX) ? 0 : gi;
      draft_out[r * block_size + step] = winner;
      const int32_t clamped =
          (winner < 0 || winner >= full_vocab) ? 0 : winner;
      mk_st_vol_i32(prev_tok + r, clamped);
    }
    __syncthreads();
    if (tid == 0) {
      mk_st_vol_u32(peers.seq_ptr, tag);
    }
  }
}

__global__ __launch_bounds__(32, 4) void spec_greedy_pack_draft_meta_kernel(
    const int32_t* __restrict__ verify_tokens,
    const int32_t* __restrict__ input_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ state_slots, int32_t* __restrict__ out_meta,
    int32_t actual_b, int32_t run_b, int32_t verify_k, int32_t block_size,
    int32_t max_db, int32_t dummy_slot, int32_t noise_tok) {
  const int32_t s = static_cast<int32_t>(threadIdx.x);
  if (s >= run_b) return;
  const int32_t max_dt = max_db * block_size;
  const int32_t off_tokens = 0;
  const int32_t off_positions = max_dt;
  const int32_t off_slots = 2 * max_dt;
  const int32_t off_anchors = 2 * max_dt + max_db;
  const int32_t off_markov_prev = 2 * max_dt + 2 * max_db;

  int32_t tok = 0;
  int32_t pos = 1;
  int32_t slot = dummy_slot;
  if (s < actual_b) {
    const int32_t base = s * verify_k;
    int32_t acc = 1;
    while (acc < verify_k &&
           verify_tokens[base + acc - 1] == input_tokens[base + acc]) {
      ++acc;
    }
    tok = verify_tokens[base + acc - 1];
    pos = positions[base] + acc;
    slot = state_slots[s];
  }
  out_meta[off_slots + s] = slot;
  out_meta[off_anchors + s] = pos;
  out_meta[off_markov_prev + s] = tok;
  const int32_t row_off = s * block_size;
  for (int32_t j = 0; j < block_size; ++j) {
    out_meta[off_tokens + row_off + j] = (j == 0) ? tok : noise_tok;
    out_meta[off_positions + row_off + j] = pos + j;
  }
}

// ============================================================================
// Exact Full-Vocab INT8 TensorCore Markov (m16n8k32.s8 + __dp4a) + Exact
// Gumbel Upper-Bound Skip (gumbel(u32) <= 22.874 < 22.90) + Compact-Meta.
// ============================================================================

constexpr float kGumbelUpperBound = 22.90f;

__device__ __forceinline__ int32_t mk_warp_sum_i32(int32_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float mk_warp_max_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ float mk_g8_max_f32(float v) {
#pragma unroll
  for (int mask = 4; mask <= 16; mask <<= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

__device__ __forceinline__ void mk_mma_m16n8k32_s8_s8_s32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0,
    uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, int32_t c0,
    int32_t c1, int32_t c2, int32_t c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1),
        "r"(c2), "r"(c3));
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2;
  (void)a3; (void)b0; (void)b1; (void)c0; (void)c1; (void)c2; (void)c3;
#endif
}

__device__ __forceinline__ int32_t mk_pack_4i8_from_f32(float a, float b,
                                                        float c, float d,
                                                        float inv_scale) {
  auto q = [&](float x) -> uint32_t {
    const int qi = __float2int_rn(x * inv_scale);
    const int cl = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    return static_cast<uint32_t>(cl) & 0xFFu;
  };
  return static_cast<int32_t>(q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24));
}

__global__ __launch_bounds__(256, 4) void v41_markov_quant_head_i8_kernel(
    const uint4* __restrict__ head_bf16_u4, int2* __restrict__ out_i8_i2,
    float* __restrict__ out_scales, int32_t num_rows) {
  const int32_t row =
      static_cast<int32_t>(blockIdx.x) * 8 + static_cast<int32_t>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (row >= num_rows) return;
  const uint4 raw = __ldg(head_bf16_u4 + static_cast<int64_t>(row) * 32 + lane);
  auto bf = [](uint32_t bits) -> float {
    const float x = __uint_as_float(bits);
    return isfinite(x) ? x : 0.0f;
  };
  const float v0 = bf((raw.x & 0xFFFFu) << 16);
  const float v1 = bf(raw.x & 0xFFFF0000u);
  const float v2 = bf((raw.y & 0xFFFFu) << 16);
  const float v3 = bf(raw.y & 0xFFFF0000u);
  const float v4 = bf((raw.z & 0xFFFFu) << 16);
  const float v5 = bf(raw.z & 0xFFFF0000u);
  const float v6 = bf((raw.w & 0xFFFFu) << 16);
  const float v7 = bf(raw.w & 0xFFFF0000u);

  float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  m = fmaxf(m, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
  const float rmax = mk_warp_max_f32(m);
  const float scale = rmax * (1.0f / 127.0f);
  const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  if (lane == 0) out_scales[row] = scale;
  out_i8_i2[static_cast<int64_t>(row) * 32 + lane] =
      make_int2(mk_pack_4i8_from_f32(v0, v1, v2, v3, inv),
                mk_pack_4i8_from_f32(v4, v5, v6, v7, inv));
}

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

template <int R_FIXED>
__global__ __launch_bounds__(512, 2) void v41_markov_scan_step_i8_kernel(
    const __half* __restrict__ base_logits_fp16,
    const __half* __restrict__ markov_embed_fp16,
    const void* __restrict__ markov_head_i8,
    const float* __restrict__ markov_head_scales,
    const int32_t* __restrict__ anchor_tokens,
    const int32_t* __restrict__ prev_tok, float* __restrict__ ws_val,
    int32_t* __restrict__ ws_idx, int32_t num_seqs, int32_t block_size,
    int32_t step, int32_t local_vocab, int32_t full_vocab, int32_t vocab_start,
    int32_t num_ctas, MkDraws draws) {
  using onecat::sm80::DrawKey;
  constexpr int kWarps = 16;
  constexpr int kCap = (R_FIXED > 0) ? R_FIXED : kMkMaxR;
  constexpr int kEmbStrideU32 = 68;  // 64 u32 (256B) + 4 pad => 16B aligned & bank-conflict free
  __shared__ DrawKey s_draw[kCap];
  __shared__ int32_t s_tok[kCap];
  __shared__ uint32_t s_emb_i8[kCap][kEmbStrideU32];
  __shared__ float s_emb_sc[kCap];
  __shared__ float s_wval[kWarps][kCap];
  __shared__ int32_t s_wid[kWarps][kCap];

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t v0 =
      (cta == 0)
          ? 0
          : (static_cast<int32_t>((static_cast<int64_t>(cta) * local_vocab) /
                                  num_ctas) &
             ~1);
  const int32_t v1 =
      (cta + 1 == num_ctas)
          ? local_vocab
          : (static_cast<int32_t>(
                 (static_cast<int64_t>(cta + 1) * local_vocab) / num_ctas) &
             ~1);
  const int64_t seq_logit_stride =
      static_cast<int64_t>(block_size) * local_vocab;

  // 1. Load tokens/draw keys and quantize active markov_embed[prev] rows on-the-fly in SMEM.
  if (tid < num_seqs) {
    int32_t tok = (step == 0) ? __ldg(anchor_tokens + tid)
                              : mk_ld_vol_i32(prev_tok + tid);
    if (tok < 0 || tok >= full_vocab) tok = 0;
    s_tok[tid] = tok;
    s_draw[tid] =
        (draws.temperatures == nullptr)
            ? DrawKey{}
            : onecat::sm80::draw_key(__ldg(draws.seeds + tid),
                                     __ldg(draws.positions + tid) + step,
                                     __ldg(draws.temperatures + tid));
  }
  __syncthreads();

  if (warp < num_seqs) {
    const uint4 raw = __ldg(
        reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(markov_embed_fp16) +
            static_cast<int64_t>(s_tok[warp]) * 256) +
        lane);
    const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
    auto clean = [](float x) -> float { return isfinite(x) ? x : 0.0f; };
    const float v0f = clean(f01.x), v1f = clean(f01.y);
    const float v2f = clean(f23.x), v3f = clean(f23.y);
    const float v4f = clean(f45.x), v5f = clean(f45.y);
    const float v6f = clean(f67.x), v7f = clean(f67.y);
    float m = fmaxf(fmaxf(fabsf(v0f), fabsf(v1f)), fmaxf(fabsf(v2f), fabsf(v3f)));
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v4f), fabsf(v5f)), fmaxf(fabsf(v6f), fabsf(v7f))));
    const float rmax = mk_warp_max_f32(m);
    const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    s_emb_i8[warp][lane * 2] =
        static_cast<uint32_t>(mk_pack_4i8_from_f32(v0f, v1f, v2f, v3f, inv));
    s_emb_i8[warp][lane * 2 + 1] =
        static_cast<uint32_t>(mk_pack_4i8_from_f32(v4f, v5f, v6f, v7f, inv));
    if (lane == 0) {
      s_emb_sc[warp] = rmax * (1.0f / 127.0f);
    }
  }
  __syncthreads();

  const __half* const step_logits =
      base_logits_fp16 + static_cast<int64_t>(step) * local_vocab;

  if constexpr (R_FIXED == 1) {
    // 1 warp/vocab row, 256B coalesced int2 loads + register-cached embedding + __dp4a!
    const int32_t e0 = static_cast<int32_t>(s_emb_i8[0][lane * 2]);
    const int32_t e1 = static_cast<int32_t>(s_emb_i8[0][lane * 2 + 1]);
    const float emb_sc = s_emb_sc[0];
    const DrawKey key = s_draw[0];
    const auto* const head_i2 = static_cast<const int2*>(markov_head_i8);

    float bv0 = -INFINITY;
    int32_t bi0 = INT_MAX;
    for (int32_t v = v0 + warp; v < v1; v += kWarps) {
      const int2 w = __ldcs(head_i2 + static_cast<int64_t>(v) * 32 + lane);
      int32_t dot = __dp4a(e0, w.x, 0);
      dot = __dp4a(e1, w.y, dot);
      dot = mk_warp_sum_i32(dot);
      if (lane == 0) {
        const float h_sc = __ldg(markov_head_scales + v);
        const float raw = fmaf(static_cast<float>(dot), emb_sc * h_sc,
                               __half2float(__ldg(step_logits + v)));
        const int32_t gid = vocab_start + v;
        float sc = raw;
        bool check = true;
        if (key.scale > 0.0f) {
          const float scaled = raw * key.scale;
          if (scaled + kGumbelUpperBound > bv0) {
            sc = scaled + onecat::sm80::word_noise(key, gid);
          } else {
            check = false;
          }
        }
        if (check && (sc > bv0 || (sc == bv0 && gid < bi0))) {
          bv0 = sc;
          bi0 = gid;
        }
      }
    }
    if (lane == 0) {
      s_wval[warp][0] = bv0;
      s_wid[warp][0] = bi0;
    }
  } else {
    // Native SM80 INT8 TensorCore m16n8k32.s8: 16 vocab rows x 8 (or 16) seqs/warp!
    // Only 4 K-steps (64 int8s/step) = 2x fewer HBM bytes & 2x fewer loop iters than BF16!
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;
    const int r_even = t_lane * 2;
    const int r_odd = r_even + 1;
    const auto* const head_u4 = static_cast<const uint4*>(markov_head_i8);

    float bv0 = -INFINITY, bv1 = -INFINITY;
    int32_t bi0 = INT_MAX, bi1 = INT_MAX;
    float bv2 = -INFINITY, bv3 = -INFINITY;
    int32_t bi2 = INT_MAX, bi3 = INT_MAX;
    float fl0 = -INFINITY, fl1 = -INFINITY;
    float fl2 = -INFINITY, fl3 = -INFINITY;

    auto upd_one = [&](int r_seq, int32_t v_idx, int32_t idot, float h_sc,
                       float floor_v, float& bv, int32_t& bi) {
      if (v_idx < v1) {
        const float raw = fmaf(
            static_cast<float>(idot), s_emb_sc[r_seq] * h_sc,
            __half2float(__ldg(step_logits +
                               static_cast<int64_t>(r_seq) * seq_logit_stride +
                               v_idx)));
        const int32_t gid = vocab_start + v_idx;
        const DrawKey key = s_draw[r_seq];
        float sc = raw;
        if (key.scale > 0.0f) {
          const float scaled = raw * key.scale;
          if (scaled + kGumbelUpperBound > floor_v) {
            sc = scaled + onecat::sm80::word_noise(key, gid);
          } else {
            return;
          }
        }
        if (sc > bv || (sc == bv && gid < bi)) {
          bv = sc;
          bi = gid;
        }
      }
    };

    for (int32_t v_blk = v0 + warp * 16; v_blk < v1; v_blk += kWarps * 16) {
      const int32_t vr0 = (v_blk + g_lane < v1) ? (v_blk + g_lane) : (v1 - 1);
      const int32_t vr1 =
          (v_blk + g_lane + 8 < v1) ? (v_blk + g_lane + 8) : (v1 - 1);
      const uint4* const w_row0 = head_u4 + static_cast<int64_t>(vr0) * 16;
      const uint4* const w_row1 = head_u4 + static_cast<int64_t>(vr1) * 16;

      int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int k_u32 = ks * 16;
        uint4 w0 = __ldcs(w_row0 + ks * 4 + t_lane);
        uint4 w1 = __ldcs(w_row1 + ks * 4 + t_lane);
        ::onecat::sm80::transpose_4x4_u32(w0.x, w0.y, w0.z, w0.w, lane);
        ::onecat::sm80::transpose_4x4_u32(w1.x, w1.y, w1.z, w1.w, lane);

        uint32_t b0_lo = 0u, b1_lo = 0u, b0_hi = 0u, b1_hi = 0u;
        if (g_lane < num_seqs) {
          b0_lo = s_emb_i8[g_lane][k_u32 + t_lane];
          b1_lo = s_emb_i8[g_lane][k_u32 + 4 + t_lane];
          b0_hi = s_emb_i8[g_lane][k_u32 + 8 + t_lane];
          b1_hi = s_emb_i8[g_lane][k_u32 + 12 + t_lane];
        }
        mk_mma_m16n8k32_s8_s8_s32(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, b0_lo,
                                  b1_lo, d0, d1, d2, d3);
        mk_mma_m16n8k32_s8_s8_s32(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, b0_hi,
                                  b1_hi, d0, d1, d2, d3);
        if constexpr (R_FIXED == 0) {
          uint32_t c0_lo = 0u, c1_lo = 0u, c0_hi = 0u, c1_hi = 0u;
          if ((g_lane + 8) < num_seqs) {
            c0_lo = s_emb_i8[g_lane + 8][k_u32 + t_lane];
            c1_lo = s_emb_i8[g_lane + 8][k_u32 + 4 + t_lane];
            c0_hi = s_emb_i8[g_lane + 8][k_u32 + 8 + t_lane];
            c1_hi = s_emb_i8[g_lane + 8][k_u32 + 12 + t_lane];
          }
          mk_mma_m16n8k32_s8_s8_s32(e0, e1, e2, e3, w0.x, w1.x, w0.y, w1.y,
                                    c0_lo, c1_lo, e0, e1, e2, e3);
          mk_mma_m16n8k32_s8_s8_s32(e0, e1, e2, e3, w0.z, w1.z, w0.w, w1.w,
                                    c0_hi, c1_hi, e0, e1, e2, e3);
        }
      }
      const float hs0 = __ldg(markov_head_scales + vr0);
      const float hs1 = __ldg(markov_head_scales + vr1);
      if (r_even < num_seqs) {
        upd_one(r_even, v_blk + g_lane, d0, hs0, fl0, bv0, bi0);
      }
      if (r_odd < num_seqs) {
        upd_one(r_odd, v_blk + g_lane, d1, hs0, fl1, bv1, bi1);
      }
      fl0 = mk_g8_max_f32(bv0);
      fl1 = mk_g8_max_f32(bv1);
      if (r_even < num_seqs) {
        upd_one(r_even, v_blk + g_lane + 8, d2, hs1, fl0, bv0, bi0);
      }
      if (r_odd < num_seqs) {
        upd_one(r_odd, v_blk + g_lane + 8, d3, hs1, fl1, bv1, bi1);
      }
      fl0 = mk_g8_max_f32(bv0);
      fl1 = mk_g8_max_f32(bv1);
      if constexpr (R_FIXED == 0) {
        if (r_even + 8 < num_seqs) {
          upd_one(r_even + 8, v_blk + g_lane, e0, hs0, fl2, bv2, bi2);
        }
        if (r_odd + 8 < num_seqs) {
          upd_one(r_odd + 8, v_blk + g_lane, e1, hs0, fl3, bv3, bi3);
        }
        fl2 = mk_g8_max_f32(bv2);
        fl3 = mk_g8_max_f32(bv3);
        if (r_even + 8 < num_seqs) {
          upd_one(r_even + 8, v_blk + g_lane + 8, e2, hs1, fl2, bv2, bi2);
        }
        if (r_odd + 8 < num_seqs) {
          upd_one(r_odd + 8, v_blk + g_lane + 8, e3, hs1, fl3, bv3, bi3);
        }
        fl2 = mk_g8_max_f32(bv2);
        fl3 = mk_g8_max_f32(bv3);
      }
    }

    auto reduce_g8 = [](float& bv, int32_t& bi) {
#pragma unroll
      for (int mask = 4; mask <= 16; mask <<= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
    };
    reduce_g8(bv0, bi0);
    reduce_g8(bv1, bi1);
    if constexpr (R_FIXED == 0) {
      reduce_g8(bv2, bi2);
      reduce_g8(bv3, bi3);
    }
    if (g_lane == 0) {
      if (r_even < ((R_FIXED > 0) ? R_FIXED : num_seqs)) {
        s_wval[warp][r_even] = bv0;
        s_wid[warp][r_even] = bi0;
      }
      if (r_odd < ((R_FIXED > 0) ? R_FIXED : num_seqs)) {
        s_wval[warp][r_odd] = bv1;
        s_wid[warp][r_odd] = bi1;
      }
      if constexpr (R_FIXED == 0) {
        if (r_even + 8 < num_seqs) {
          s_wval[warp][r_even + 8] = bv2;
          s_wid[warp][r_even + 8] = bi2;
        }
        if (r_odd + 8 < num_seqs) {
          s_wval[warp][r_odd + 8] = bv3;
          s_wid[warp][r_odd + 8] = bi3;
        }
      }
    }
  }
  __syncthreads();

  if (tid < num_seqs) {
    const int r = tid;
    float mv = -INFINITY;
    int32_t mid = INT_MAX;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float v = s_wval[w][r];
      const int32_t id = s_wid[w][r];
      if (v > mv || (v == mv && id < mid)) {
        mv = v;
        mid = id;
      }
    }
    ws_val[r * kMkMaxCtas + cta] = mv;
    ws_idx[r * kMkMaxCtas + cta] = mid;
  }
}

}  // namespace

extern "C" OnecatStatus onecat_spec_markov_multi_step_bf16(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_multi_step_bf16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_markov_multi_step_bf16");
  }
  const int32_t num_seqs = desc->num_seqs;
  // num_seqs == 0 acts as an explicit per-device module preload hook so CUDA 12
  // lazy loading never races across TP4 peers during concurrent P2P polling.
  if (num_seqs == 0) {
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_kernel<1>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_kernel<2>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_kernel<8>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_kernel<0>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_reduce_step_kernel<1>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_reduce_step_kernel<2>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_reduce_step_kernel<3>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_reduce_step_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, spec_greedy_pack_draft_meta_kernel);
    (void)cudaGetLastError();
    return ONECAT_OK;
  }
  if (!desc->base_logits_fp16 || !desc->markov_embed_fp16 ||
      !desc->markov_head_bf16 || !desc->prev_or_anchor_tokens ||
      !desc->draft_out || !desc->workspace ||
      desc->workspace_bytes < kMkStateMinBytes || num_seqs < 0 ||
      num_seqs > kMkMaxR || desc->block_size <= 0 || desc->local_vocab <= 0 ||
      desc->full_vocab <= 0 ||
      (desc->draw_temperatures && (!desc->draw_seeds || !desc->draw_positions))) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_multi_step_bf16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }

  MkTop1Peers peers{};
  peers.world_size = 1;
  if (desc->p2p_ll_handle != nullptr) {
    Tp4Top1BufsPod pod{};
    OnecatStatus st =
        onecat::comm::p2p_ll_get_top1_bufs(desc->p2p_ll_handle, &pod);
    if (st != ONECAT_OK) return st;
    const int32_t W = pod.world_size;
    const int32_t rk = pod.rank;
    if (W < 2 || W > 4 || rk < 0 || rk >= W) {
      onecat::detail::set_last_error(
          "onecat_spec_markov_multi_step_bf16: invalid p2p_ll world_size/rank");
      return ONECAT_ERR_UNSUPPORTED;
    }
    peers.buf_self = pod.top1[rk];
    peers.buf_p0 = pod.top1[(rk + 1) % W];
    peers.buf_p1 = (W >= 3) ? pod.top1[(rk + 2) % W] : nullptr;
    peers.buf_p2 = (W == 4) ? pod.top1[(rk + 3) % W] : nullptr;
    peers.seq_ptr = pod.top1_seq;
    peers.world_size = W;
    peers.rank = rk;
    peers.has_p2p = 1;
  }

  int sm_count = 80;
  int dev_id = onecat::detail::unwrap_stream_device(stream);
  if (dev_id < 0) (void)cudaGetDevice(&dev_id);
  if (dev_id >= 0) {
    (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                 dev_id);
  }
  // Zero inter-CTA grid barrier: launch full sm_count CTAs (capped by kMkMaxCtas)
  // for each step's vocab scan followed by a 1-CTA reducer + P2P-LL top-1 kernel.
  const int32_t num_ctas =
      (sm_count > 0 && sm_count <= kMkMaxCtas)
          ? sm_count
          : ((sm_count > kMkMaxCtas) ? kMkMaxCtas : 80);

  int32_t* base_i32 = static_cast<int32_t*>(desc->workspace);
  int32_t* prev_tok = base_i32 + 2;
  float* ws_val = reinterpret_cast<float*>(base_i32 + 32);
  int32_t* ws_idx = base_i32 + 32 + kMkMaxR * kMkMaxCtas;

  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* logits_h = static_cast<const __half*>(desc->base_logits_fp16);
  const auto* emb_h = static_cast<const __half*>(desc->markov_embed_fp16);
  const auto* head_bf16 = static_cast<const uint16_t*>(desc->markov_head_bf16);

  const MkDraws draws{desc->draw_temperatures, desc->draw_seeds, desc->draw_positions};
  for (int32_t step = 0; step < desc->block_size; ++step) {
    if (num_seqs == 1) {
      v41_markov_scan_step_kernel<1><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, prev_tok,
          ws_val, ws_idx, num_seqs, desc->block_size, step, desc->local_vocab,
          desc->full_vocab, desc->vocab_start, num_ctas, draws);
    } else if (num_seqs == 2) {
      v41_markov_scan_step_kernel<2><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, prev_tok,
          ws_val, ws_idx, num_seqs, desc->block_size, step, desc->local_vocab,
          desc->full_vocab, desc->vocab_start, num_ctas, draws);
    } else if (num_seqs <= 4) {
      v41_markov_scan_step_kernel<4><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, prev_tok,
          ws_val, ws_idx, num_seqs, desc->block_size, step, desc->local_vocab,
          desc->full_vocab, desc->vocab_start, num_ctas, draws);
    } else if (num_seqs <= 8) {
      v41_markov_scan_step_kernel<8><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, prev_tok,
          ws_val, ws_idx, num_seqs, desc->block_size, step, desc->local_vocab,
          desc->full_vocab, desc->vocab_start, num_ctas, draws);
    } else {
      v41_markov_scan_step_kernel<0><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, prev_tok,
          ws_val, ws_idx, num_seqs, desc->block_size, step, desc->local_vocab,
          desc->full_vocab, desc->vocab_start, num_ctas, draws);
    }
    if (peers.world_size == 4) {
      v41_markov_reduce_step_kernel<4><<<1, 512, 0, cu_stream>>>(
          ws_val, ws_idx, desc->draft_out, prev_tok, peers, num_seqs,
          desc->block_size, step, desc->full_vocab, num_ctas);
    } else if (peers.world_size == 3) {
      v41_markov_reduce_step_kernel<3><<<1, 512, 0, cu_stream>>>(
          ws_val, ws_idx, desc->draft_out, prev_tok, peers, num_seqs,
          desc->block_size, step, desc->full_vocab, num_ctas);
    } else if (peers.world_size == 2) {
      v41_markov_reduce_step_kernel<2><<<1, 512, 0, cu_stream>>>(
          ws_val, ws_idx, desc->draft_out, prev_tok, peers, num_seqs,
          desc->block_size, step, desc->full_vocab, num_ctas);
    } else {
      v41_markov_reduce_step_kernel<1><<<1, 512, 0, cu_stream>>>(
          ws_val, ws_idx, desc->draft_out, prev_tok, peers, num_seqs,
          desc->block_size, step, desc->full_vocab, num_ctas);
    }
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_markov_multi_step_bf16");
}

extern "C" OnecatStatus onecat_spec_greedy_pack_draft_meta(
    const int32_t* verify_tokens, const int32_t* input_tokens,
    const int32_t* positions, const int32_t* state_slots,
    int32_t* out_draft_meta, int32_t actual_b, int32_t run_b,
    int32_t verify_k, int32_t draft_block_size, int32_t max_draft_batch,
    int32_t dummy_state_slot, int32_t noise_token_id, OnecatStream stream) {
  if (!verify_tokens || !input_tokens || !positions || !state_slots ||
      !out_draft_meta || actual_b < 0 || run_b <= 0 || actual_b > run_b ||
      run_b > 32 || run_b > max_draft_batch || verify_k <= 0 ||
      draft_block_size <= 0 || max_draft_batch <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_greedy_pack_draft_meta: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_greedy_pack_draft_meta");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  spec_greedy_pack_draft_meta_kernel<<<1, 32, 0, cu_stream>>>(
      verify_tokens, input_tokens, positions, state_slots, out_draft_meta,
      actual_b, run_b, verify_k, draft_block_size, max_draft_batch,
      dummy_state_slot, noise_token_id);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_greedy_pack_draft_meta");
}

extern "C" OnecatStatus onecat_spec_markov_quant_head_i8(
    const void* head_bf16, void* out_head_i8, float* out_head_scales,
    int32_t num_rows, int32_t rank_dim, OnecatStream stream) {
  constexpr const char* kWhat = "onecat_spec_markov_quant_head_i8";
  if (num_rows == 0) return ONECAT_OK;
  if (!head_bf16 || !out_head_i8 || !out_head_scales || num_rows < 0 ||
      rank_dim != 256) {
    onecat::detail::set_last_error("%s: invalid arg", kWhat);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, kWhat);
  }
  const unsigned blocks = static_cast<unsigned>((num_rows + 7) / 8);
  v41_markov_quant_head_i8_kernel<<<blocks, 256, 0,
                                    onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const uint4*>(head_bf16), static_cast<int2*>(out_head_i8),
      out_head_scales, num_rows);
  return onecat::detail::check_cuda(cudaGetLastError(), kWhat);
}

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

extern "C" OnecatStatus onecat_spec_markov_multi_step_i8(
    const OnecatSpecMarkovDesc* desc, const void* markov_head_i8,
    const float* markov_head_scales, OnecatStream stream) {
  constexpr const char* kWhat = "onecat_spec_markov_multi_step_i8";
  if (desc == nullptr) {
    onecat::detail::set_last_error("%s: null desc", kWhat);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, kWhat);
  }
  const int32_t num_seqs = desc->num_seqs;
  if (num_seqs == 0) {
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, v41_markov_quant_head_i8_kernel);
    (void)cudaFuncGetAttributes(&attr, v41_dspark_compact_meta_kernel);
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_i8_kernel<1>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_i8_kernel<2>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_i8_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_i8_kernel<8>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_scan_step_i8_kernel<0>);
    (void)cudaGetLastError();
    return ONECAT_OK;
  }
  if (!desc->base_logits_fp16 || !desc->markov_embed_fp16 || !markov_head_i8 ||
      !markov_head_scales || !desc->prev_or_anchor_tokens || !desc->draft_out ||
      !desc->workspace || desc->workspace_bytes < kMkStateMinBytes ||
      num_seqs < 0 || num_seqs > kMkMaxR || desc->block_size <= 0 ||
      desc->local_vocab <= 0 || desc->full_vocab <= 0 ||
      (desc->draw_temperatures &&
       (!desc->draw_seeds || !desc->draw_positions))) {
    onecat::detail::set_last_error("%s: invalid arg", kWhat);
    return ONECAT_ERR_INVALID_ARG;
  }

  MkTop1Peers peers{};
  peers.world_size = 1;
  if (desc->p2p_ll_handle != nullptr) {
    Tp4Top1BufsPod pod{};
    OnecatStatus st =
        onecat::comm::p2p_ll_get_top1_bufs(desc->p2p_ll_handle, &pod);
    if (st != ONECAT_OK) return st;
    const int32_t W = pod.world_size;
    const int32_t rk = pod.rank;
    if (W < 2 || W > 4 || rk < 0 || rk >= W) {
      onecat::detail::set_last_error("%s: invalid p2p_ll world_size/rank",
                                     kWhat);
      return ONECAT_ERR_UNSUPPORTED;
    }
    peers.buf_self = pod.top1[rk];
    peers.buf_p0 = pod.top1[(rk + 1) % W];
    peers.buf_p1 = (W >= 3) ? pod.top1[(rk + 2) % W] : nullptr;
    peers.buf_p2 = (W == 4) ? pod.top1[(rk + 3) % W] : nullptr;
    peers.seq_ptr = pod.top1_seq;
    peers.world_size = W;
    peers.rank = rk;
    peers.has_p2p = 1;
  }

  int sm_count = 80;
  int dev_id = onecat::detail::unwrap_stream_device(stream);
  if (dev_id < 0) (void)cudaGetDevice(&dev_id);
  if (dev_id >= 0) {
    (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                 dev_id);
  }
  const int32_t num_ctas =
      (sm_count > 0 && sm_count <= kMkMaxCtas)
          ? sm_count
          : ((sm_count > kMkMaxCtas) ? kMkMaxCtas : 80);

  int32_t* base_i32 = static_cast<int32_t*>(desc->workspace);
  int32_t* prev_tok = base_i32 + 2;
  float* ws_val = reinterpret_cast<float*>(base_i32 + 32);
  int32_t* ws_idx = base_i32 + 32 + kMkMaxR * kMkMaxCtas;

  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* logits_h = static_cast<const __half*>(desc->base_logits_fp16);
  const auto* emb_h = static_cast<const __half*>(desc->markov_embed_fp16);
  const MkDraws draws{desc->draw_temperatures, desc->draw_seeds,
                      desc->draw_positions};

  for (int32_t step = 0; step < desc->block_size; ++step) {
    if (num_seqs == 1) {
      v41_markov_scan_step_i8_kernel<1><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, markov_head_i8, markov_head_scales,
          desc->prev_or_anchor_tokens, prev_tok, ws_val, ws_idx, num_seqs,
          desc->block_size, step, desc->local_vocab, desc->full_vocab,
          desc->vocab_start, num_ctas, draws);
    } else if (num_seqs == 2) {
      v41_markov_scan_step_i8_kernel<2><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, markov_head_i8, markov_head_scales,
          desc->prev_or_anchor_tokens, prev_tok, ws_val, ws_idx, num_seqs,
          desc->block_size, step, desc->local_vocab, desc->full_vocab,
          desc->vocab_start, num_ctas, draws);
    } else if (num_seqs <= 4) {
      v41_markov_scan_step_i8_kernel<4><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, markov_head_i8, markov_head_scales,
          desc->prev_or_anchor_tokens, prev_tok, ws_val, ws_idx, num_seqs,
          desc->block_size, step, desc->local_vocab, desc->full_vocab,
          desc->vocab_start, num_ctas, draws);
    } else if (num_seqs <= 8) {
      v41_markov_scan_step_i8_kernel<8><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, markov_head_i8, markov_head_scales,
          desc->prev_or_anchor_tokens, prev_tok, ws_val, ws_idx, num_seqs,
          desc->block_size, step, desc->local_vocab, desc->full_vocab,
          desc->vocab_start, num_ctas, draws);
    } else {
      v41_markov_scan_step_i8_kernel<0><<<num_ctas, 512, 0, cu_stream>>>(
          logits_h, emb_h, markov_head_i8, markov_head_scales,
          desc->prev_or_anchor_tokens, prev_tok, ws_val, ws_idx, num_seqs,
          desc->block_size, step, desc->local_vocab, desc->full_vocab,
          desc->vocab_start, num_ctas, draws);
    }
    if (peers.world_size == 4) {
      v41_markov_reduce_step_kernel<4><<<1, 512, 0, cu_stream>>>(
          ws_val, ws_idx, desc->draft_out, prev_tok, peers, num_seqs,
          desc->block_size, step, desc->full_vocab, num_ctas);
    } else if (peers.world_size == 3) {
      v41_markov_reduce_step_kernel<3><<<1, 512, 0, cu_stream>>>(
          ws_val, ws_idx, desc->draft_out, prev_tok, peers, num_seqs,
          desc->block_size, step, desc->full_vocab, num_ctas);
    } else if (peers.world_size == 2) {
      v41_markov_reduce_step_kernel<2><<<1, 512, 0, cu_stream>>>(
          ws_val, ws_idx, desc->draft_out, prev_tok, peers, num_seqs,
          desc->block_size, step, desc->full_vocab, num_ctas);
    } else {
      v41_markov_reduce_step_kernel<1><<<1, 512, 0, cu_stream>>>(
          ws_val, ws_idx, desc->draft_out, prev_tok, peers, num_seqs,
          desc->block_size, step, desc->full_vocab, num_ctas);
    }
  }
  return onecat::detail::check_cuda(cudaGetLastError(), kWhat);
}
