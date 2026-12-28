// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — SM80 kernels behind onecat_gemm_fp8_tiles: many E4M3 or E2M3 matrices with one
// power-of-two scale per row and 64-column half, each with its own input, in one launch.
//   - Decode: a CTA owns one tile of 32 rows, its warps split the columns. Every warp has
//     a cp.async ring of its own; sums stay in FP32 and are exact in the weights.
//   - Prefill: a warp owns one tile, all warps of a CTA share the inputs of 64 tokens.
//
// Of 16 columns, lane L with g = L >> 2, c = L & 3 brings eight FP16 pairs [j][f]: columns
// 2c + 8f and 2c + 8f + 1 of row g + 8 * j. A prepared block holds them as
//   codes      uint4 [i][L ^ ((L >> 1) & 4)], see E4M3 (132 uint4 per block) and E2M3 (100)
//   exponents  uint2 [g], word h for columns 32 * h + 0..31, byte j = row g + 8 * j. A byte
//              is the biased FP32 exponent of the scale, made larger by what a code read as
//              FP16 is too small: 2^8 for E4M3, 2^14 for E2M3.
// E4M3 matrices with one scale per 32 rows and 32 columns (E4M3Block32) are the codes alone, 2048
// bytes per block. Their FP32 scales stay in an array of their own.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include "sm8_common.cuh"

#include "onecat/ops_fp8_tiles.h"
#include "runtime/internal.hpp"

#include <atomic>
#include <cstdint>

namespace onecat::fp8_tiles {

using sm8::sm8_cp16;
using sm8::sm8_cp16z;
using sm8::sm8_cp8;
using sm8::sm8_cp_commit;
using sm8::sm8_cp_wait;
using sm8::sm8_hfma2u_fp16;
using sm8::sm8_ldsm4;

constexpr int kRows = ONECAT_FP8_TILE_ROWS;
constexpr int kCols = ONECAT_FP8_TILE_COLS;
constexpr int kExpVecs = 2 * kRows / 16;  // uint4 of exponents per block

enum PartFlag : int {
  kSwiglu = 1,   // silu(rows 0-15) * rows 16-31
  kPairSum = 2,  // rows 0-15 + rows 16-31
  kAdd = 4,      // on top of what the output holds
  kFp32 = 8,
  kSixBits = 16,  // E2M3
};

struct PartK {
  const half* x;
  const char* tiles;
  void* out;
  int64_t ldx;
  int64_t ldo;
  int blocks;     // k / 64
  int num_tiles;
  int first_cta;  // along grid y
  int flags;
  const float* scales;  // E4M3Block32: [num_tiles][2 * blocks]
};

struct Params {
  PartK parts[ONECAT_FP8_TILES_MAX_PARTS];
  int num_parts;
  int m;
};

__device__ __forceinline__ int find_part(const Params& p, int cta) {
  int i = 0;
  while (i + 1 < p.num_parts && cta >= p.parts[i + 1].first_cta) ++i;
  return i;
}

// Bits of `a` where `mask` has ones, of `b` elsewhere: one LOP3.
__device__ __forceinline__ uint32_t pick(uint32_t a, uint32_t b, uint32_t mask) {
  return (a & mask) | (b & ~mask);
}

// uint4 i of a lane holds columns 16 * i + 0..15, word j its pairs [j][0] (bits 15, 13..7 of
// each half, in place) and [j][1] (sign in bit 14, the rest in bits 6..0).
struct E4M3 {
  static constexpr int kCodeVecs = 4;  // uint4 per lane and block
  static constexpr int kBytes = ONECAT_FP8_TILE_BYTES;
  static constexpr int kBias = 8;
  static constexpr int kExponent = 104;  // of a scale of 2^-15 in the prefill kernel, see row_scale
  static constexpr float kUnit = 0.00390625f;  // 2^-8: what its sums are too large

  __device__ __forceinline__ static uint32_t pair_bits(uint32_t code) {
    return ((code & 0x80u) << 8) | ((code & 0x7Fu) << 7);
  }
  // `at`: the lane's first uint4 of a block. Steps of 16 columns, in order.
  __device__ __forceinline__ void pairs(uint32_t (&v)[4][2], const uint4* at, int step) {
    const uint4 w4 = at[step * 32];
    const uint32_t w[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j][0] = w[j] & 0xBF80BF80u;
      v[j][1] = pick(w[j] << 1, w[j] << 7, 0x80008000u) & 0xBF80BF80u;
    }
  }
};

// The same codes without exponents behind them: a block's scales are two FP32 numbers elsewhere.
struct E4M3Block32 : E4M3 {
  static constexpr int kBytes = 32 * kCodeVecs * 16;
};

template <class Code>
constexpr bool kScalesApart = false;
template <>
constexpr bool kScalesApart<E4M3Block32> = true;

// Every three words of a lane hold 16 columns. In each half of word t = 0..2: the pair [t][0] in
// place (bits 15, 11..7), [t][1] (sign in bit 14, the rest in bits 6..2), and in the bits 13, 12,
// 1, 0 a third of the pairs [3][k]: of k = t the four lowest bits, or for t = 2 the signs and
// highest bits of both, where a rotation by 14 + k takes them to the bits 15 and 11.
struct E2M3 {
  static constexpr int kCodeVecs = 3;
  static constexpr int kBytes = ONECAT_FP6_TILE_BYTES;
  static constexpr int kBias = 14;
  static constexpr int kExponent = 112;
  static constexpr float kUnit = 1.0f;

  uint32_t kept[3];

  __device__ __forceinline__ static uint32_t pair_bits(uint32_t code) {
    return ((code & 0x20u) << 10) | ((code & 0x1Fu) << 7);
  }
  __device__ __forceinline__ void pairs(uint32_t (&v)[4][2], const uint4* at, int step) {
    uint32_t w[3];
    if (step == 0) {
      const uint4 a = at[0];
      w[0] = a.x, w[1] = a.y, w[2] = a.z, kept[0] = a.w;
    } else if (step == 1) {
      const uint2 a = *reinterpret_cast<const uint2*>(at + 32);
      w[0] = kept[0], w[1] = a.x, w[2] = a.y;
    } else if (step == 2) {
      const uint2 a = reinterpret_cast<const uint2*>(at + 32)[1];
      const uint4 b = at[64];
      w[0] = a.x, w[1] = a.y, w[2] = b.x;
      kept[0] = b.y, kept[1] = b.z, kept[2] = b.w;
    } else {
      w[0] = kept[0], w[1] = kept[1], w[2] = kept[2];
    }
    constexpr uint32_t kAll = 0x8F808F80u;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      v[j][0] = w[j] & kAll;
      v[j][1] = pick(w[j] << 1, w[j] << 5, 0x80008000u) & kAll;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const uint32_t low = pick(w[k] >> 3, w[k] << 7, 0x06000600u);
      v[3][k] = pick(__funnelshift_l(w[2], w[2], 14 + k), low, 0x88008800u) & kAll;
    }
  }
};

// C = A * B, for the first product of a sum.
__device__ __forceinline__ void mma_first(float* c, uint32_t a0, uint32_t a1,
                                          uint32_t a2, uint32_t a3, uint32_t b0,
                                          uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

constexpr float kMostHalf = 65504.0f;

// The product of a gate can go beyond FP16. As infinity it would spoil all that follows.
__device__ __forceinline__ void store(void* out, int64_t at, float v, int flags) {
  if (flags & kFp32) {
    static_cast<float*>(out)[at] = v;
  } else {
    half* const to = static_cast<half*>(out) + at;
    if (flags & kAdd) v += __half2float(*to);
    if (fabsf(v) > kMostHalf) v = copysignf(kMostHalf, v);
    *to = __float2half_rn(v);
  }
}

// ---- Decode ----

template <int W, int ST, int TB>
struct DecodeShape {
  static constexpr int kTok = 8 * TB;
  static constexpr int kVecE = 32 * E4M3::kCodeVecs;  // the exponents follow the longer codes
  static constexpr int kVecX = kVecE + kExpVecs;
  static constexpr int kSlot = kVecX + 64 * TB;  // uint4 per ring stage: a block, its inputs
  static constexpr int kRing = W * ST * kSlot * 16;
  static constexpr int kReduce = W * kTok * kRows * 4;
  static constexpr int kSmem = kRing > kReduce ? kRing : kReduce;
};

// What a warp of a CTA adds to the sums of a tile for the tokens row0..row0 + m - 1.
template <class Code, int W, int ST, int TB>
__device__ __forceinline__ void decode_columns(const PartK& q, uint4* smem, int tile, int row0,
                                               int m, int tid, float (&acc)[TB][2][4]) {
  using S = DecodeShape<W, ST, TB>;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c4 = lane & 3;
  const int blocks = q.blocks;
  const int first = (warp * blocks) / W;
  const int mine = ((warp + 1) * blocks) / W - first;

  const char* pw =
      q.tiles + (static_cast<int64_t>(tile) * blocks + first) * Code::kBytes + lane * 16;
  const half* px[TB];
  int xn[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) {
    const int row = b * 8 + g;
    xn[b] = row < m ? 16 : 0;
    px[b] = q.x + static_cast<int64_t>(row0 + (row < m ? row : 0)) * q.ldx + first * kCols + c4 * 8;
  }

  const float* ps = q.scales + (static_cast<int64_t>(tile) * blocks + first) * 2;

  uint4* const wring = smem + warp * ST * S::kSlot;
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
  const uint32_t d_x =
      static_cast<uint32_t>((S::kVecX + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16);
  const uint32_t r_x = static_cast<uint32_t>(
      (S::kVecX + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16);
  const int r_w = lane ^ ((lane >> 1) & 4);

  int left = mine;
  auto issue = [&](int slot) {
    if (left > 0) {
      const uint32_t dst = ring + static_cast<uint32_t>(slot * S::kSlot * 16);
#pragma unroll
      for (int i = 0; i < Code::kCodeVecs; ++i)
        sm8_cp16(dst + static_cast<uint32_t>(i * 512 + lane * 16), pw + i * 512);
      if constexpr (kScalesApart<Code>) {
        if (lane == 0) sm8_cp8(dst + static_cast<uint32_t>(S::kVecE * 16), ps);
        ps += 2;
      } else if (lane < kExpVecs) {
        sm8_cp16(dst + static_cast<uint32_t>((S::kVecE + lane) * 16), pw + Code::kCodeVecs * 512);
      }
#pragma unroll
      for (int b = 0; b < TB; ++b) {
        const uint32_t to = dst + d_x + static_cast<uint32_t>(b * 1024);
        sm8_cp16z(to, px[b], xn[b]);
        sm8_cp16z(to + 512u, px[b] + 32, xn[b]);
        px[b] += kCols;
      }
      pw += Code::kBytes;
      --left;
    }
    sm8_cp_commit();
  };
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) issue(s);

  int st = 0;
  for (int u = 0; u < mine; ++u) {
    sm8_cp_wait<ST - 2>();
    __syncwarp();
    issue(st == 0 ? ST - 1 : st - 1);
    const uint4* const stage = wring + st * S::kSlot;
    const uint32_t stage_b = ring + static_cast<uint32_t>(st * S::kSlot * 16);
    st = (st + 1 == ST) ? 0 : (st + 1);
    const uint2 ev = reinterpret_cast<const uint2*>(stage + S::kVecE)[kScalesApart<Code> ? 0 : g];
    Code codes;
#pragma unroll
    for (int half64 = 0; half64 < 2; ++half64) {
      uint32_t xb[TB][4];
#pragma unroll
      for (int b = 0; b < TB; ++b)
        sm8_ldsm4(stage_b + r_x + static_cast<uint32_t>(b * 1024 + half64 * 512), xb[b]);
      float sum[TB][2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint32_t v[4][2];
        codes.pairs(v, stage + r_w, half64 * 2 + i);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t a0 = v[2 * h][0], a1 = v[2 * h + 1][0];
          const uint32_t a2 = v[2 * h][1], a3 = v[2 * h + 1][1];
#pragma unroll
          for (int b = 0; b < TB; ++b) {
            if (i == 0) {
              mma_first(sum[b][h], a0, a1, a2, a3, xb[b][0], xb[b][1]);
            } else {
              sm8::sm8_mma_fp16(sum[b][h], a0, a1, a2, a3, xb[b][2], xb[b][3]);
            }
          }
        }
      }
      const uint32_t e = half64 == 0 ? ev.x : ev.y;
      float scale[4];
      if constexpr (kScalesApart<Code>) {
        // Codes read as FP16 are 2^8 too small.
        scale[0] = scale[1] = scale[2] = scale[3] = __uint_as_float(e) * 256.0f;
      } else {
        scale[0] = __uint_as_float((e << 23) & 0x7F800000u);
        scale[1] = __uint_as_float((e << 15) & 0x7F800000u);
        scale[2] = __uint_as_float((e << 7) & 0x7F800000u);
        scale[3] = __uint_as_float((e >> 1) & 0x7F800000u);
      }
#pragma unroll
      for (int b = 0; b < TB; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int n = 0; n < 4; ++n)
            acc[b][h][n] = fmaf(sum[b][h][n], scale[2 * h + (n >> 1)], acc[b][h][n]);
    }
  }
}

// `Block32`: all parts are E4M3Block32, or none is.
template <int W, int ST, int TB, bool Block32>
__global__ __launch_bounds__(W * 32) void fp8_tiles_decode_kernel(const Params p) {
  using S = DecodeShape<W, ST, TB>;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c4 = lane & 3;

  // Token blocks vary fastest: CTAs that share weights run together and hit L2.
  const int cta = static_cast<int>(blockIdx.y);
  const int part = find_part(p, cta);
  const int flags = p.parts[part].flags;
  const int tile = cta - p.parts[part].first_cta;
  const int row0 = static_cast<int>(blockIdx.x) * S::kTok;
  const int m = min(S::kTok, p.m - row0);

  float acc[TB][2][4];
#pragma unroll
  for (int b = 0; b < TB; ++b)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[b][h][v] = 0.0f;
  if constexpr (Block32) {
    decode_columns<E4M3Block32, W, ST, TB>(p.parts[part], smem, tile, row0, m, tid, acc);
  } else if ((flags & kSixBits) != 0) {
    decode_columns<E2M3, W, ST, TB>(p.parts[part], smem, tile, row0, m, tid, acc);
  } else {
    decode_columns<E4M3, W, ST, TB>(p.parts[part], smem, tile, row0, m, tid, acc);
  }
  sm8_cp_wait<0>();

  __syncthreads();
  float* const base = reinterpret_cast<float*>(smem);
  float* const own = base + warp * S::kTok * kRows;
#pragma unroll
  for (int b = 0; b < TB; ++b)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int v = 0; v < 4; ++v)
        own[(b * 8 + 2 * c4 + (v & 1)) * kRows + 16 * h + 8 * (v >> 1) + g] = acc[b][h][v];
  __syncthreads();

  const bool pairs = (flags & (kSwiglu | kPairSum)) != 0;
  const int64_t ldo = p.parts[part].ldo;
  void* const out = p.parts[part].out;
  const int64_t col = static_cast<int64_t>(tile) * (pairs ? 16 : 32) + lane;
  for (int row = warp; row < m; row += W) {
    float y = 0.0f;
#pragma unroll
    for (int w = 0; w < W; ++w) y += base[(w * S::kTok + row) * kRows + lane];
    if (pairs) {
      const float other = __shfl_down_sync(0xFFFFFFFFu, y, 16);
      if (lane >= 16) continue;
      y = (flags & kSwiglu) ? silu(y) * other : y + other;
    }
    store(out, static_cast<int64_t>(row0 + row) * ldo + col, y, flags);
  }
}

// ---- Prefill ----

template <int W, int ST, int G>
struct PrefillShape {
  static_assert(W * 32 * 2 == 8 * G * 8, "a stage takes two copies of inputs per thread");
  static constexpr int kTok = 8 * G;
  static constexpr int kVecE = 32 * E4M3::kCodeVecs;
  static constexpr int kVecs = kVecE + kExpVecs;  // uint4 per warp: a block of the longer codes
  static constexpr int kOffX = W * kVecs;
  static constexpr int kSlot = kOffX + 8 * kTok;
  static constexpr int kSmem = ST * kSlot * 16;
};

// The scale of one row in FP16, twice, for a stored exponent byte. The weights come out 1 / kUnit
// too large: exact for scales down to 2^-23 (E4M3) or 2^-21 (E2M3), off by at most 2^-33 or 2^-25
// below that.
template <class Code>
__device__ __forceinline__ uint32_t row_scale(uint32_t e) {
  const uint32_t s = ((e & 0xFFu) - Code::kExponent) << 10;
  return s | (s << 16);
}

__device__ __forceinline__ void ldsm2(uint32_t addr, uint32_t& d0, uint32_t& d1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(d0), "=r"(d1)
               : "r"(addr)
               : "memory");
}

// The sums of a warp's tile for the tokens row0..row0 + m - 1. A warp without a tile brings inputs.
template <class Code, int W, int ST, int G>
__device__ __forceinline__ void prefill_tile(const PartK& q, uint4* smem, int tile, bool live,
                                             int row0, int m, int tid, float (&acc)[G][2][4]) {
  using S = PrefillShape<W, ST, G>;
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c4 = lane & 3;
  const int blocks = q.blocks;

  const char* pw =
      q.tiles + (live ? static_cast<int64_t>(tile) * blocks * Code::kBytes : 0) + lane * 16;
  const int row = tid >> 2;
  const int xn = row < m ? 16 : 0;
  const half* px = q.x + static_cast<int64_t>(row0 + (row < m ? row : 0)) * q.ldx + c4 * 8;
  const uint32_t d_w = static_cast<uint32_t>((warp * S::kVecs + lane) * 16);
  const uint32_t d_x =
      static_cast<uint32_t>((S::kOffX + row * 4 + (c4 ^ ((row >> 1) & 3))) * 16);
  constexpr uint32_t kStageB = S::kSlot * 16;
  constexpr uint32_t kHalfX = 4 * S::kTok * 16;

  uint32_t w_stage = 0;
  int left = blocks;
  auto issue = [&]() {
    if (left > 0) {
      const uint32_t dst = ring + w_stage;
      if (live) {
#pragma unroll
        for (int i = 0; i < Code::kCodeVecs; ++i)
          sm8_cp16(dst + d_w + static_cast<uint32_t>(i * 512), pw + i * 512);
        if (lane < kExpVecs) sm8_cp16(dst + d_w + S::kVecE * 16u, pw + Code::kCodeVecs * 512);
      }
      sm8_cp16z(dst + d_x, px, xn);
      sm8_cp16z(dst + d_x + kHalfX, px + 32, xn);
      px += kCols;
      pw += Code::kBytes;
      --left;
    }
    sm8_cp_commit();
    w_stage = (w_stage + kStageB == ST * kStageB) ? 0u : (w_stage + kStageB);
  };
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) issue();

  const int r_w = warp * S::kVecs + (lane ^ ((lane >> 1) & 4));
  const int r_e = (warp * S::kVecs + S::kVecE) * 2 + g;
  // The first 16 lanes name the rows of two 8 x 8 pieces, for 16 columns.
  auto x_row = [&](int i) {
    const int column = (2 * i + ((lane >> 3) & 1)) ^ (((lane & 7) >> 1) & 3);
    return static_cast<uint32_t>((S::kOffX + (lane & 7) * 4 + column) * 16);
  };
  const uint32_t r_x[2] = {x_row(0), x_row(1)};

  uint32_t r_stage = 0;
  for (int u = 0; u < blocks; ++u) {
    sm8_cp_wait<ST - 2>();
    __syncthreads();
    issue();
    const uint4* const stage = smem + r_stage / 16;
    if (live) {
      const uint2 ev = reinterpret_cast<const uint2*>(stage)[r_e];
      Code codes;
#pragma unroll
      for (int half64 = 0; half64 < 2; ++half64) {
        const uint32_t e = half64 == 0 ? ev.x : ev.y;
        const uint32_t s2[4] = {row_scale<Code>(e), row_scale<Code>(e >> 8),
                                row_scale<Code>(e >> 16), row_scale<Code>(e >> 24)};
        // 16 columns at a time: more weights in registers at once would not leave room for
        // two CTAs per SM.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint32_t v[4][2], a[2][4];
          codes.pairs(v, stage + r_w, half64 * 2 + i);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            a[j >> 1][j & 1] = sm8_hfma2u_fp16(v[j][0], s2[j], 0x80008000u);
            a[j >> 1][2 + (j & 1)] = sm8_hfma2u_fp16(v[j][1], s2[j], 0x80008000u);
          }
#pragma unroll
          for (int b = 0; b < G; ++b) {
            uint32_t x0, x1;
            ldsm2(ring + r_stage + r_x[i] + static_cast<uint32_t>(b * 512) +
                      static_cast<uint32_t>(half64) * kHalfX,
                  x0, x1);
#pragma unroll
            for (int h = 0; h < 2; ++h)
              sm8::sm8_mma_fp16(acc[b][h], a[h][0], a[h][1], a[h][2], a[h][3], x0, x1);
          }
        }
      }
    }
    r_stage = (r_stage + kStageB == ST * kStageB) ? 0u : (r_stage + kStageB);
  }
}

template <int W, int ST, int G>
__global__ __launch_bounds__(W * 32, 16 / W) void fp8_tiles_prefill_kernel(const Params p) {
  using S = PrefillShape<W, ST, G>;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c4 = lane & 3;

  const int cta = static_cast<int>(blockIdx.y);
  const int part = find_part(p, cta);
  const int flags = p.parts[part].flags;
  const int tile = (cta - p.parts[part].first_cta) * W + (tid >> 5);
  const bool live = tile < p.parts[part].num_tiles;
  const int row0 = static_cast<int>(blockIdx.x) * S::kTok;
  const int m = min(S::kTok, p.m - row0);

  float acc[G][2][4];
#pragma unroll
  for (int b = 0; b < G; ++b)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[b][h][v] = 0.0f;
  const bool six = (flags & kSixBits) != 0;
  if (six) {
    prefill_tile<E2M3, W, ST, G>(p.parts[part], smem, tile, live, row0, m, tid, acc);
  } else {
    prefill_tile<E4M3, W, ST, G>(p.parts[part], smem, tile, live, row0, m, tid, acc);
  }
  sm8_cp_wait<0>();
  if (!live) return;

  const float unit = six ? E2M3::kUnit : E4M3::kUnit;
  const bool pairs = (flags & (kSwiglu | kPairSum)) != 0;
  const int64_t ldo = p.parts[part].ldo;
  void* const out = p.parts[part].out;
#pragma unroll
  for (int b = 0; b < G; ++b) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int token = b * 8 + 2 * c4 + (v & 1);
      if (token >= m) continue;
      const float lo = acc[b][0][v] * unit;
      const float hi = acc[b][1][v] * unit;
      const int r = 8 * (v >> 1) + g;
      const int64_t at = static_cast<int64_t>(row0 + token) * ldo;
      if (pairs) {
        const float y = (flags & kSwiglu) ? silu(lo) * hi : lo + hi;
        store(out, at + static_cast<int64_t>(tile) * 16 + r, y, flags);
      } else {
        store(out, at + static_cast<int64_t>(tile) * 32 + r, lo, flags);
        store(out, at + static_cast<int64_t>(tile) * 32 + 16 + r, hi, flags);
      }
    }
  }
}

// ---- Preparation: file order -> tensor core order, block by block in place ----

// Code of a row and column in file order: 8 bits each, or 6 bits each from the lowest one on.
template <class Code>
__device__ __forceinline__ uint32_t code_at(const uint8_t* codes, int row, int col) {
  if constexpr (Code::kCodeVecs == 4) {
    return codes[row * kCols + col];
  } else {
    const uint8_t* const at = codes + row * (kCols * 6 / 8) + col / 4 * 3;
    const uint32_t four = at[0] | (static_cast<uint32_t>(at[1]) << 8) |
                          (static_cast<uint32_t>(at[2]) << 16);
    return (four >> (6 * (col & 3))) & 0x3Fu;
  }
}

// Word n of a lane: what Code::pairs takes apart. `pair(j, f, half)` gives the code of that place
// in the pair [j][f] of the word's 16 columns.
template <class Code, class Pair>
__device__ __forceinline__ uint32_t lane_word(int t, Pair pair) {
  uint32_t w = 0u;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t near = Code::pair_bits(pair(t, 0, h)), far = Code::pair_bits(pair(t, 1, h));
    uint32_t bits;
    if constexpr (Code::kCodeVecs == 4) {
      bits = near | ((far & 0x8000u) >> 1) | ((far & 0x7FFFu) >> 7);
    } else {
      bits = near | ((far & 0x8000u) >> 1) | ((far & 0x7FFFu) >> 5);
      if (t < 2) {
        const uint32_t v = Code::pair_bits(pair(3, t, h));
        bits |= ((v & 0x0600u) << 3) | ((v >> 7) & 3u);
      } else {
        // The rotation takes bits 13 and 12 to the other half.
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          bits |= (Code::pair_bits(pair(3, k, h)) >> 15) << (1 - k);
          bits |= ((Code::pair_bits(pair(3, k, 1 - h)) >> 11) & 1u) << (13 - k);
        }
      }
    }
    w |= bits << (16 * h);
  }
  return w;
}

template <class Code>
__global__ __launch_bounds__(32 * Code::kCodeVecs) void fp8_tiles_prepare_kernel(
    uint4* __restrict__ tiles, int64_t blocks) {
  constexpr int kCodes = 32 * Code::kCodeVecs;
  constexpr int kWords = Code::kCodeVecs;  // per 16 columns
  __shared__ __align__(16) uint4 smem[kCodes + kExpVecs];
  const uint8_t* const codes = reinterpret_cast<const uint8_t*>(smem);
  const uint8_t* const exps = codes + kCodes * 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int slot = tid & 31;
  const int lane = slot ^ ((slot >> 1) & 4);
  const int g = lane >> 2;
  for (int64_t b = blockIdx.x; b < blocks; b += gridDim.x) {
    uint4* const block = tiles + b * (kCodes + kExpVecs);
    smem[tid] = block[tid];
    if (tid < kExpVecs) smem[kCodes + tid] = block[kCodes + tid];
    __syncthreads();
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = 4 * (tid >> 5) + j;
      const int col = n / kWords * 16 + (lane & 3) * 2;
      w[j] = lane_word<Code>(n % kWords, [&](int row8, int far, int half) {
        return code_at<Code>(codes, g + 8 * row8, col + 8 * far + half);
      });
    }
    uint32_t e[4] = {0u, 0u, 0u, 0u};
    if (tid < kExpVecs) {
#pragma unroll
      for (int k = 0; k < 4; ++k)  // word k: group 2 * tid + k / 2, columns of half k % 2
#pragma unroll
        for (int j = 0; j < 4; ++j)
          e[k] |= (static_cast<uint32_t>(exps[(2 * tid + (k >> 1) + 8 * j) * 2 + (k & 1)]) +
                   Code::kBias)
                  << (8 * j);
    }
    __syncthreads();
    block[tid] = make_uint4(w[0], w[1], w[2], w[3]);
    if (tid < kExpVecs) block[kCodes + tid] = make_uint4(e[0], e[1], e[2], e[3]);
    __syncthreads();
  }
}

// ---- E4M3Block32: made from rows, and unpacked again for cuBLASLt ----

// uint4 by uint4, `groups` of 16 columns per row: 512 bytes of a tile hold one group of its rows.
__global__ __launch_bounds__(256) void fp8_tiles_from_rows_kernel(
    const uint8_t* __restrict__ rows, uint4* __restrict__ tiles, int groups, int64_t vecs) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t row_bytes = static_cast<int64_t>(groups) * 16;
  for (int64_t at = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; at < vecs;
       at += stride) {
    const int slot = static_cast<int>(at & 31);
    const int lane = slot ^ ((slot >> 1) & 4);
    const int64_t tile = (at >> 5) / groups, group = (at >> 5) % groups;
    const uint8_t* const from =
        rows + (tile * kRows + (lane >> 2)) * row_bytes + group * 16 + 2 * (lane & 3);
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      w[j] = lane_word<E4M3>(j, [&](int row8, int far, int half) {
        return static_cast<uint32_t>(from[8 * row8 * row_bytes + 8 * far + half]);
      });
    }
    tiles[at] = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

// Tiles side by side -> FP16 [16 * groups][32 * num_tiles]: a column of the matrix after the other.
// A CTA takes four tiles and 32 columns, which have one scale per tile.
__global__ __launch_bounds__(128, 8) void fp8_tiles_unpack_kernel(
    const uint4* __restrict__ tiles, const float* __restrict__ scales, half* __restrict__ out,
    int num_tiles, int groups) {
  // [column][two rows]. The column moves the row pairs around, so that no two lanes of a warp
  // write to the same bank; four pairs next to each other stay together.
  __shared__ __align__(16) uint32_t smem[16][64];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c4 = lane & 3;
  const int first_tile = static_cast<int>(blockIdx.x) * 4;
  const int tile = first_tile + warp;
  const bool live = tile < num_tiles;
  const int group = static_cast<int>(blockIdx.y) * 2;
  const int64_t rows = static_cast<int64_t>(num_tiles) * kRows;

  uint4 q[2] = {};
  float scale = 0.0f;
  if (live) {
    const uint4* const from =
        tiles + (static_cast<int64_t>(tile) * groups + group) * 32 + (lane ^ ((lane >> 1) & 4));
    q[0] = __ldcs(from);
    q[1] = __ldcs(from + 32);
    scale = __ldg(scales + static_cast<int64_t>(tile) * (groups / 2) + group / 2) * 256.0f;
  }
  const half2 scale2 = __float2half2_rn(scale);
  const bool in_fp16 = __half2float(__low2half(scale2)) == scale;

  const int row8 = tid & 15;
  half* const to = out + static_cast<int64_t>(group * 16) * rows + first_tile * kRows + row8 * 8;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (live) {
      uint32_t v[4][2];
      E4M3().pairs(v, &q[i], 0);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          half2 x = *reinterpret_cast<const half2*>(&v[j][f]);
          if (in_fp16) {
            x = __hmul2(x, scale2);
          } else {
            const float2 y = __half22float2(x);
            x = __floats2half2_rn(y.x * scale, y.y * scale);
          }
          // Two columns of row g + 8 * j: with those of the next row they make two rows of a column.
          const uint32_t mine = *reinterpret_cast<const uint32_t*>(&x);
          const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, mine, 4);
          const uint32_t two = (g & 1) == 0 ? __byte_perm(mine, other, 0x5410u)
                                            : __byte_perm(other, mine, 0x7632u);
          const int column = 8 * f + 2 * c4 + (g & 1);
          smem[column][(warp * 16 + 4 * j + (g >> 1)) ^ ((column & 7) << 2)] = two;
        }
      }
    }
    __syncthreads();
    if (first_tile * kRows + row8 * 8 < rows) {
#pragma unroll
      for (int half16 = 0; half16 < 2; ++half16) {
        const int column = (tid >> 4) + 8 * half16;
        *reinterpret_cast<uint4*>(to + static_cast<int64_t>(16 * i + column) * rows) =
            *reinterpret_cast<const uint4*>(&smem[column][(row8 ^ (column & 7)) * 4]);
      }
    }
    if (i == 0) __syncthreads();
  }
}

template <class Kernel, class Args>
OnecatStatus launch(Kernel kernel, std::atomic<uint32_t>& smem_mask, int smem, int threads,
                    dim3 grid, const Args& p, int dev, cudaStream_t stream) {
  if (smem > 48 * 1024) {
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if (bit == 0u || (smem_mask.load(std::memory_order_relaxed) & bit) == 0u) {
      ONECAT_CUDA_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      if (bit != 0u) smem_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  kernel<<<grid, threads, smem, stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_gemm_fp8_tiles");
}

template <int W, int ST, int TB, bool Block32>
OnecatStatus launch_decode(const Params& p, int ctas, int dev, cudaStream_t stream) {
  using S = DecodeShape<W, ST, TB>;
  static std::atomic<uint32_t> mask{0u};
  return launch(fp8_tiles_decode_kernel<W, ST, TB, Block32>, mask, S::kSmem, W * 32,
                dim3(static_cast<unsigned int>((p.m + S::kTok - 1) / S::kTok),
                     static_cast<unsigned int>(ctas)),
                p, dev, stream);
}

template <int W, int ST, int G>
OnecatStatus launch_prefill(const Params& p, int ctas, int dev, cudaStream_t stream) {
  using S = PrefillShape<W, ST, G>;
  static std::atomic<uint32_t> mask{0u};
  return launch(fp8_tiles_prefill_kernel<W, ST, G>, mask, S::kSmem, W * 32,
                dim3(static_cast<unsigned int>((p.m + S::kTok - 1) / S::kTok),
                     static_cast<unsigned int>(ctas)),
                p, dev, stream);
}

}  // namespace onecat::fp8_tiles
