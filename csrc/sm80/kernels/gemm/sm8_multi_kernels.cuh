// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — SM80 kernels behind onecat_gemm_sm8_multi (one launch, many
// SM8-G128 projections, each with its own input).
//   - Decode: one 64-column tile per CTA, split-K across warps, a private
//     cp.async ring per warp, FP32 group scaling, fixed-order SMEM reduction.
//     Two-plane matrices run as 32 columns x both planes per CTA, so every tile
//     costs the same and none finishes late.
//   - Prefill: 32*W columns x 8*G tokens per CTA, weights scaled while unpacking.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include "sm8_common.cuh"

#include "onecat/ops_gemm.h"
#include "runtime/internal.hpp"

#include <atomic>
#include <cstdint>

namespace onecat::sm8 {

struct PartK {
  const half* x;
  const uint4* w;
  const uint4* s;
  int64_t ldx;
  int groups;  // k / 128
};

enum SegFlag : int {
  kSegRelu2 = 1,
  kSegFp32 = 2,
  kSegPair = 4,  // two-column stores are naturally aligned
  kSegDual = 8,  // parts are two planes of one matrix: 32 columns per CTA
};

struct SegK {
  void* out;
  int64_t ldo;
  int n;
  int first_part;
  int groups;     // 128-input groups per CTA: summed over parts, or one plane
  int first_col;  // first CTA column of this segment
  int flags;
};

struct MultiParams {
  PartK parts[ONECAT_SM8_MAX_PARTS];
  SegK segs[ONECAT_SM8_MAX_SEGMENTS];
  int num_segs;
  int m;
  float limit;
};

// Same rounding as wide_res.cu::clamped_relu2_scalar, so fused and separate
// activations agree bit for bit.
__device__ __forceinline__ float clamped_relu2(float x, float limit) {
  const float xf = __half2float(__float2half_rn(x));
  if (!(xf > 0.0f)) return isnan(xf) ? xf : 0.0f;
  const float c = (limit > 0.0f) ? (limit * tanhf(xf / limit)) : xf;
  const float r = __half2float(__float2half_rn(c));
  return r * r;
}

__device__ __forceinline__ void store_one(void* out, int64_t at, float v,
                                          int flags) {
  if (flags & kSegFp32) {
    static_cast<float*>(out)[at] = v;
  } else {
    static_cast<half*>(out)[at] = __float2half_rn(v);
  }
}

__device__ __forceinline__ int find_segment(const MultiParams& p, int tile) {
  int sg = 0;
  while (sg + 1 < p.num_segs && tile >= p.segs[sg + 1].first_col) ++sg;
  return sg;
}

template <int W, int ST, int TB>
struct DecodeShape {
  static constexpr int kTok = 8 * TB;
  static constexpr int kOffX = 128;
  static constexpr int kOffS = 128 + 32 * TB;
  static constexpr int kSlot = kOffS + 8;  // uint4 per ring stage
  static constexpr int kRow = 68;          // floats per reduction row
  static constexpr int kRing = W * ST * kSlot * 16;
  static constexpr int kReduce = W * kTok * kRow * 4;
  static constexpr int kSmem = kRing > kReduce ? kRing : kReduce;
};

template <int W, int ST, int TB>
__global__ __launch_bounds__(W * 32) void sm8_multi_decode_kernel(
    const MultiParams p) {
  using S = DecodeShape<W, ST, TB>;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c4 = lane & 3;

  // Token blocks vary fastest: CTAs that share weights run together and hit L2.
  const int ctile = static_cast<int>(blockIdx.y);
  const int sg = find_segment(p, ctile);
  const int flags = p.segs[sg].flags;
  const bool dual = (flags & kSegDual) != 0;
  const int n = p.segs[sg].n;
  const int n_pad = (n + 63) & ~63;
  const int index = ctile - p.segs[sg].first_col;
  const int tile = dual ? index >> 1 : index;
  const int side = dual ? index & 1 : 0;  // columns 0-31 or 32-63 of the tile
  const int row0 = static_cast<int>(blockIdx.x) * S::kTok;
  const int m = min(S::kTok, p.m - row0);

  // Each warp owns a run of 32-input units; a 128-input group may be shared by
  // two warps, each scaling its own partial sum.
  const int units = 4 * p.segs[sg].groups;
  const int u_begin = (warp * units) / W;
  const int mine_units = ((warp + 1) * units) / W - u_begin;
  int part = p.segs[sg].first_part;
  int at0 = u_begin;
  while (mine_units > 0 && at0 >= 4 * p.parts[part].groups) {
    at0 -= 4 * p.parts[part].groups;
    ++part;
  }
  int left = mine_units;
  int part_left = left > 0 ? 4 * p.parts[part].groups - at0 : 0;

  int xb_n[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) xb_n[b] = (b * 8 + g < m) ? 16 : 0;
  // Weight vector 2 * L + h of a tile holds columns 32 * h + 0..31 for lane L. A
  // dual CTA takes the same half of both planes and stages plane q as half q.
  const int plane_w = dual ? lane & 1 : 0;
  const int plane_s = dual ? (lane >> 3) & 1 : 0;
  const int vec_w = dual ? (lane & ~1) + side : lane;
  const int vec_s = 2 * (lane & 7) + (dual ? side : (lane >> 3) & 1);
  const uint4* pw = nullptr;
  const uint2* ps = nullptr;
  const half* px[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) px[b] = nullptr;
  auto bind = [&](int at) {
    pw = p.parts[part + plane_w].w + static_cast<int64_t>(at) * 2 * n_pad +
         tile * 64 + vec_w;
    ps = reinterpret_cast<const uint2*>(
             p.parts[part + plane_s].s +
             static_cast<int64_t>(at >> 2) * (n_pad >> 3) + tile * 8) +
         vec_s;
    const half* x = p.parts[part].x + at * 32 + c4 * 8;
    const int64_t ldx = p.parts[part].ldx;
#pragma unroll
    for (int b = 0; b < TB; ++b)
      px[b] = x + static_cast<int64_t>(row0 + (xb_n[b] ? b * 8 + g : 0)) * ldx;
  };
  if (left > 0) bind(at0);

  uint4* const wring = smem + warp * ST * S::kSlot;
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
  const uint32_t d_w0 = static_cast<uint32_t>((lane ^ ((lane >> 3) & 1)) * 16);
  const uint32_t d_w1 = d_w0 + 512u;
  const uint32_t d_x =
      static_cast<uint32_t>((S::kOffX + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16);
  const uint32_t d_s =
      static_cast<uint32_t>((S::kOffS + (lane & 7)) * 16 + (lane & 8));
  const int sw = (lane >> 2) & 1;
  const int r_w0 = (2 * lane) ^ sw;
  const int r_w1 = (2 * lane + 1) ^ sw;
  const uint32_t r_x = static_cast<uint32_t>(
      (S::kOffX + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) *
      16);

  int until_flush = ((part_left + 3) & 3) + 1;
  auto issue = [&](int slot) {
    if (left > 0) {
      if (part_left == 0) {
        ++part;
        part_left = 4 * p.parts[part].groups;
        bind(0);
      }
      const uint32_t dst = ring + static_cast<uint32_t>(slot * S::kSlot * 16);
      sm8_cp16(dst + d_w0, pw);
      sm8_cp16(dst + d_w1, pw + 32);
      sm8_cp16(dst + 1024u + d_w0, pw + n_pad);
      sm8_cp16(dst + 1024u + d_w1, pw + n_pad + 32);
#pragma unroll
      for (int b = 0; b < TB; ++b) {
        sm8_cp16z(dst + d_x + static_cast<uint32_t>(b * 512), px[b], xb_n[b]);
        px[b] += 32;
      }
      // Scales travel with the last unit this warp owns of each group.
      const bool closes = (part_left & 3) == 1;
      if ((closes || left == 1) && lane < 16) sm8_cp8(dst + d_s, ps);
      if (closes) ps += n_pad >> 2;
      pw += 2 * n_pad;
      --part_left;
      --left;
    }
    sm8_cp_commit();
  };
#pragma unroll
  for (int st = 0; st < ST - 1; ++st) issue(st);

  float acc[TB][4][4];
#pragma unroll
  for (int b = 0; b < TB; ++b)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[b][j][v] = 0.0f;

  float tmp[TB][4][4];
#pragma unroll
  for (int b = 0; b < TB; ++b)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) tmp[b][j][v] = 0.0f;

  int st = 0;
  for (int u = 0; u < mine_units; ++u) {
    sm8_cp_wait<ST - 2>();
    __syncwarp();
    issue(st == 0 ? ST - 1 : st - 1);
    const uint4* const stage = wring + st * S::kSlot;
    const uint32_t stage_b = ring + static_cast<uint32_t>(st * S::kSlot * 16);
    st = (st + 1 == ST) ? 0 : (st + 1);
    uint32_t xb[TB][4];
#pragma unroll
    for (int b = 0; b < TB; ++b)
      sm8_ldsm4(stage_b + r_x + static_cast<uint32_t>(b * 512), xb[b]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 w0 = stage[i * 64 + r_w0];
      const uint4 w1 = stage[i * 64 + r_w1];
      const uint32_t wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const uint32_t a0 = sm8_raw_pair(wd[2 * jj]);
        const uint32_t a1 = sm8_raw_pair(wd[2 * jj + 1]);
        const uint32_t a2 = sm8_raw_pair(sm8_rot8(wd[2 * jj]));
        const uint32_t a3 = sm8_raw_pair(sm8_rot8(wd[2 * jj + 1]));
#pragma unroll
        for (int b = 0; b < TB; ++b)
          sm8_mma_fp16(tmp[b][jj], a0, a1, a2, a3, xb[b][2 * i],
                       xb[b][2 * i + 1]);
      }
    }
    if (--until_flush == 0 || u + 1 == mine_units) {
      const uint4 sv = stage[S::kOffS + g];
      const half2* s2 = reinterpret_cast<const half2*>(&sv);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float2 sf = __half22float2(s2[jj]);
#pragma unroll
        for (int b = 0; b < TB; ++b)
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            acc[b][jj][v] =
                fmaf(tmp[b][jj][v], v < 2 ? sf.x : sf.y, acc[b][jj][v]);
            tmp[b][jj][v] = 0.0f;
          }
      }
      until_flush = 4;
    }
  }
  sm8_cp_wait<0>();

  __syncthreads();
  float* const base = reinterpret_cast<float*>(smem);
  float* const mine = base + warp * S::kTok * S::kRow;
#pragma unroll
  for (int b = 0; b < TB; ++b)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int v = 0; v < 4; ++v)
        mine[(b * 8 + 2 * c4 + (v & 1)) * S::kRow + 16 * jj + 8 * (v >> 1) + g] =
            acc[b][jj][v];
  __syncthreads();

  if (dual && lane >= 16) return;
  const int col = tile * 64 + side * 32 + 2 * lane;
  for (int row = warp; row < m; row += W) {
    float2 sum = {0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < W; ++w) {
      const float* const from = base + (w * S::kTok + row) * S::kRow + 2 * lane;
      const float2 v = *reinterpret_cast<const float2*>(from);
      sum.x += v.x;
      sum.y += v.y;
      if (dual) {
        const float2 lo = *reinterpret_cast<const float2*>(from + 32);
        sum.x += lo.x;
        sum.y += lo.y;
      }
    }
    sum.x *= kSm8Unit;
    sum.y *= kSm8Unit;
    if (flags & kSegRelu2) {
      sum.x = clamped_relu2(sum.x, p.limit);
      sum.y = clamped_relu2(sum.y, p.limit);
    }
    const int64_t at = static_cast<int64_t>(row0 + row) * p.segs[sg].ldo + col;
    if ((flags & kSegPair) && col + 1 < n) {
      if (flags & kSegFp32) {
        *reinterpret_cast<float2*>(static_cast<float*>(p.segs[sg].out) + at) = sum;
      } else {
        *reinterpret_cast<half2*>(static_cast<half*>(p.segs[sg].out) + at) =
            __floats2half2_rn(sum.x, sum.y);
      }
    } else {
      if (col < n) store_one(p.segs[sg].out, at, sum.x, flags);
      if (col + 1 < n) store_one(p.segs[sg].out, at + 1, sum.y, flags);
    }
  }
}

// +-mag * scale in FP16 with one rounding: (+-(1024 + mag)) * s -+ 1024 * s.
__device__ __forceinline__ uint32_t sm8_scaled_pair(uint32_t q, uint32_t s2,
                                                    uint32_t neg2) {
  const uint32_t v = sm8_lop3_or_and(q, 0x807F807Fu, 0x64006400u);
  return sm8_hfma2u_fp16(v, s2, (q & 0x80008000u) ^ neg2);
}

template <int W, int ST, int G>
struct PrefillShape {
  static constexpr int kWarps = W;
  static constexpr int kTiles = kWarps / 2;  // 64-column tiles per CTA
  static constexpr int kTok = 8 * G;
  static constexpr int kOffX = 2 * kTiles * 64;
  static constexpr int kOffS = kOffX + 4 * kTok;
  static constexpr int kSlot = kOffS + 8 * kTiles;
  static constexpr int kSmem = ST * kSlot * 16;
};

template <int W, int ST, int G>
__global__ __launch_bounds__(W * 32) void sm8_multi_prefill_kernel(
    const MultiParams p) {
  using S = PrefillShape<W, ST, G>;
  constexpr int kThreads = S::kWarps * 32;
  extern __shared__ __align__(128) uint4 smem[];
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c4 = lane & 3;

  // first_col counts 64-column tiles; every segment starts on a CTA boundary.
  const int ctile = static_cast<int>(blockIdx.y) * S::kTiles;
  const int sg = find_segment(p, ctile);
  const int n = p.segs[sg].n;
  const int n_pad = (n + 63) & ~63;
  const int tile0 = ctile - p.segs[sg].first_col;
  const int row0 = static_cast<int>(blockIdx.x) * S::kTok;
  const int m = min(S::kTok, p.m - row0);
  const int my_tile = tile0 + (warp >> 1);
  const int pair = warp & 1;
  const bool w_live = tile0 * 64 + tid < n_pad;

  // Copy plan per 32-input stage: 2 weight vectors + X rows + group scales.
  constexpr int kXVec = 4 * S::kTok;
  constexpr int kXCopies = (kXVec + kThreads - 1) / kThreads;
  const uint32_t d_w = static_cast<uint32_t>((tid ^ ((tid >> 3) & 1)) * 16);
  uint32_t d_x[kXCopies];
  int x_row[kXCopies];
  int x_n[kXCopies];
#pragma unroll
  for (int j = 0; j < kXCopies; ++j) {
    const int at = tid + j * kThreads;
    const int r = at >> 2;
    x_n[j] = at < kXVec ? (r < m ? 16 : 0) : -1;
    x_row[j] = r < m ? r : 0;
    d_x[j] = static_cast<uint32_t>(
        (S::kOffX + (r & (S::kTok - 1)) * 4 + ((tid & 3) ^ ((r >> 1) & 3))) * 16);
  }
  const bool s_live = tid < 8 * S::kTiles && tile0 * 8 + tid < (n_pad >> 3);

  int part = p.segs[sg].first_part;
  int part_left = 4 * p.parts[part].groups;
  int left = 4 * p.segs[sg].groups;
  const int units = left;
  const uint4* pw;
  const uint4* ps;
  const half* px[kXCopies];
  auto bind = [&]() {
    pw = p.parts[part].w + tile0 * 64 + tid;
    ps = p.parts[part].s + tile0 * 8 + tid;
    const half* x = p.parts[part].x + (tid & 3) * 8;
#pragma unroll
    for (int j = 0; j < kXCopies; ++j)
      px[j] = x + static_cast<int64_t>(row0 + x_row[j]) * p.parts[part].ldx;
  };
  bind();

  uint32_t w_stage = 0;
  constexpr uint32_t kStageB = S::kSlot * 16;
  auto issue = [&]() {
    if (left > 0) {
      if (part_left == 0) {
        ++part;
        part_left = 4 * p.parts[part].groups;
        bind();
      }
      const uint32_t dst = ring + w_stage;
      if (w_live) {
        sm8_cp16(dst + d_w, pw);
        sm8_cp16(dst + S::kTiles * 1024u + d_w, pw + n_pad);
      }
      pw += 2 * n_pad;
#pragma unroll
      for (int j = 0; j < kXCopies; ++j) {
        if (x_n[j] >= 0) sm8_cp16z(dst + d_x[j], px[j], x_n[j]);
        px[j] += 32;
      }
      if ((part_left & 3) == 0) {  // first quarter of a 128-input group
        if (s_live)
          sm8_cp16(dst + static_cast<uint32_t>((S::kOffS + tid) * 16), ps);
        ps += n_pad >> 3;
      }
      --part_left;
      --left;
    }
    sm8_cp_commit();
    w_stage = (w_stage + kStageB == ST * kStageB) ? 0u : (w_stage + kStageB);
  };
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) issue();

  float acc[G][2][4];
#pragma unroll
  for (int b = 0; b < G; ++b)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[b][j][v] = 0.0f;
  uint32_t s2[2][2];
  uint32_t neg2[2][2];
#pragma unroll
  for (int j = 0; j < 4; ++j) s2[j >> 1][j & 1] = neg2[j >> 1][j & 1] = 0u;

  const int r_i = (warp >> 1) * 64 + 2 * lane + pair;
  const int r_w = r_i ^ ((r_i >> 3) & 1);
  const uint32_t r_x = static_cast<uint32_t>(
      (S::kOffX + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) *
      16);
  const int r_s = 2 * (S::kOffS + (warp >> 1) * 8 + g) + pair;

  uint32_t r_stage = 0;
  for (int u = 0; u < units; ++u) {
    sm8_cp_wait<ST - 2>();
    __syncthreads();
    issue();
    const uint4* stage = smem + r_stage / 16;
    if ((u & 3) == 0) {
      const uint2 sv = reinterpret_cast<const uint2*>(stage)[r_s];
      const uint32_t sw[2] = {sv.x, sv.y};
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        s2[jj][0] = (sw[jj] & 0xFFFFu) | (sw[jj] << 16);
        s2[jj][1] = (sw[jj] >> 16) | (sw[jj] & 0xFFFF0000u);
#pragma unroll
        for (int h = 0; h < 2; ++h)
          neg2[jj][h] = sm8_hfma2u_fp16(s2[jj][h], 0xE400E400u, 0x80008000u);
      }
    }
    uint32_t a[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 w = stage[i * S::kTiles * 64 + r_w];
      const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t q = wd[2 * jj + h];
          a[i][jj][h] = sm8_scaled_pair(q, s2[jj][h], neg2[jj][h]);
          a[i][jj][2 + h] = sm8_scaled_pair(sm8_rot8(q), s2[jj][h], neg2[jj][h]);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < G; ++b) {
      uint32_t x[4];
      sm8_ldsm4(ring + r_stage + r_x + static_cast<uint32_t>(b * 512), x);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
          sm8_mma_fp16(acc[b][jj], a[i][jj][0], a[i][jj][1], a[i][jj][2],
                       a[i][jj][3], x[2 * i], x[2 * i + 1]);
    }
    r_stage = (r_stage + kStageB == ST * kStageB) ? 0u : (r_stage + kStageB);
  }
  sm8_cp_wait<0>();

  const int flags = p.segs[sg].flags;
  void* const out = p.segs[sg].out;
#pragma unroll
  for (int b = 0; b < G; ++b) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int row = b * 8 + 2 * c4 + c;
      if (row >= m) continue;
      const int64_t at = static_cast<int64_t>(row0 + row) * p.segs[sg].ldo;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = my_tile * 64 + pair * 32 + 16 * jj + 8 * h + g;
          if (col >= n) continue;
          float v = acc[b][jj][2 * h + c];
          if (flags & kSegRelu2) v = clamped_relu2(v, p.limit);
          store_one(out, at + col, v, flags);
        }
      }
    }
  }
}

template <class Kernel>
OnecatStatus launch_multi(Kernel kern, std::atomic<uint32_t>& smem_mask,
                          int smem, int threads, dim3 grid,
                          const MultiParams& p, int dev, cudaStream_t stream) {
  if (smem > 48 * 1024) {
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if (bit == 0u || (smem_mask.load(std::memory_order_relaxed) & bit) == 0u) {
      ONECAT_CUDA_CHECK(cudaFuncSetAttribute(
          kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      if (bit != 0u) smem_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  kern<<<grid, threads, smem, stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_gemm_sm8_multi");
}

template <int W, int ST, int TB>
OnecatStatus launch_decode(const MultiParams& p, int tiles, int dev,
                           cudaStream_t stream) {
  using S = DecodeShape<W, ST, TB>;
  static std::atomic<uint32_t> mask{0u};
  return launch_multi(sm8_multi_decode_kernel<W, ST, TB>, mask, S::kSmem, W * 32,
                      dim3(static_cast<unsigned int>((p.m + S::kTok - 1) / S::kTok),
                           static_cast<unsigned int>(tiles)),
                      p, dev, stream);
}

template <int W, int ST, int G>
OnecatStatus launch_prefill(const MultiParams& p, int tiles, int dev,
                            cudaStream_t stream) {
  using S = PrefillShape<W, ST, G>;
  static std::atomic<uint32_t> mask{0u};
  return launch_multi(sm8_multi_prefill_kernel<W, ST, G>, mask, S::kSmem,
                      S::kWarps * 32,
                      dim3(static_cast<unsigned int>((p.m + S::kTok - 1) / S::kTok),
                           static_cast<unsigned int>(tiles / S::kTiles)),
                      p, dev, stream);
}

// Fills `out` from the public descriptor. Segments are ordered by work, largest
// first, so the longest tiles start first. Decode runs two-plane matrices as
// half tiles; prefill pads each segment to whole 128-column blocks. Returns the
// number of tiles, or 0 with the last error set.
int build_params(const OnecatGemmSm8MultiDesc& d, bool decode, MultiParams* out);

}  // namespace onecat::sm8
