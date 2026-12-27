// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — SM70 kernels behind onecat_gemm_fp8_tiles: many E4M3 or E2M3 matrices with one
// power-of-two scale per row and 32 columns, each with its own input, in one launch.
//   - Decode: a CTA owns one tile of 32 rows, its warps split the columns. Codes and inputs
//     go straight from memory to registers, one half block ahead of the products, or two
//     quarters ahead where a launch has more tiles than two per SM.
//   - Prefill: a warp owns one tile, all warps of a CTA share the inputs of 64 tokens.
//
// The m8n8k4 product of a warp is four products of 8 rows x 8 tokens x 4 columns. Lane L with
// q = (L >> 2) & 3, h = L >> 4, l = L & 3 brings row 8q + 4h + l and token 4h + l. Its sum e
// belongs to row 8q + 4h + (L & 1) + 2 * ((e >> 1) & 1), token (L & 2) + (e & 1) + 4 * (e >> 2).
//
// Of 16 columns, a lane brings eight FP16 pairs [j][f] of its row: columns 4j + 2f and
// 4j + 2f + 1. A prepared block holds them as
//   codes      see E4M3 (132 uint4 per block) and E2M3 (100)
//   exponents  uint8 [half of the columns][row], as in the file but sorted by half.
//
// An E4M3 code read as FP16 is 2^8 too small, and the scales are applied 2^16 too large. The
// weights are then exact in FP16 for scales down to 2^-23, and off by at most 2^-33 below that.
// The sums come out 2^8 too large. E2M3 codes are 2^14 too small and the scales as much too
// large: exact down to 2^-21, off by at most 2^-25 below.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include "../common/sm70_common.cuh"

#include "onecat/ops_fp8_tiles.h"
#include "runtime/internal.hpp"

#include <cstdint>

namespace onecat::fp8_tiles {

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
  const uint4* tiles;
  void* out;
  int64_t ldx;
  int64_t ldo;
  int blocks;  // k / 64
  int num_tiles;
  int first_cta;  // along grid y
  int flags;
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

using Pairs = uint32_t[4][2];

// uint4 [step of 16 columns][lane], word j its pairs [j][0] (bits 15, 13..7 of each half, in
// place) and [j][1] (sign in bit 14, the rest in bits 6..0).
struct E4M3 {
  static constexpr int kCodeVecs = 4;  // uint4 per lane and block
  static constexpr int kExponent = 96;  // of a scale of 2^-15 in FP16, see row_scale
  static constexpr float kUnit = 0.00390625f;  // 2^-8: what its sums are too large
  // The codes of 16 and of 32 columns in registers.
  struct Step {
    uint4 w;
  };
  struct Half {
    uint4 w[2];
  };

  __device__ __forceinline__ static uint32_t pair_bits(uint32_t code) {
    return ((code & 0x80u) << 8) | ((code & 0x7Fu) << 7);
  }
  // Which word of its step's 16 columns a lane's word j of uint4 i is.
  __device__ __forceinline__ static int2 place(int i, int j) { return make_int2(i, j); }
  // `at`: the lane's first uint4 of a block.
  __device__ __forceinline__ static void load(Step& to, const uint4* at, int step) {
    to.w = __ldg(at + 32 * step);
  }
  __device__ __forceinline__ static void load(Half& to, const uint4* at, int half64) {
    to.w[0] = __ldg(at + 64 * half64);
    to.w[1] = __ldg(at + 64 * half64 + 32);
  }
  __device__ __forceinline__ static void pairs(Pairs& v, const uint4& w4) {
    const uint32_t w[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j][0] = w[j] & 0xBF80BF80u;
      v[j][1] = pick(w[j] << 1, w[j] << 7, 0x80008000u) & 0xBF80BF80u;
    }
  }
  __device__ __forceinline__ static void pairs(Pairs& v, const Step& from) { pairs(v, from.w); }
  __device__ __forceinline__ static void pairs(Pairs& v, const Half& from, int step) {
    pairs(v, from.w[step]);
  }
};

// Three words t = 0..2 per step of 16 columns: words 0 and 1 of the steps 0, 1 in uint4 [0][lane],
// of the steps 2, 3 in uint4 [2][lane], word 2 of all four in uint4 [1][lane]. In each half of
// word t: the pair [t][0] in place (bits 15, 11..7), [t][1] (sign in bit 14, the rest in bits
// 6..2), and in the bits 13, 12, 1, 0 a third of the pairs [3][k]: of k = t the four lowest
// bits, or for t = 2 the signs and highest bits of both, where a rotation by 14 + k takes them
// to the bits 15 and 11.
struct E2M3 {
  static constexpr int kCodeVecs = 3;
  static constexpr int kExponent = 98;
  static constexpr float kUnit = 1.0f;
  struct Step {
    uint2 a;
    uint32_t b;
  };
  struct Half {
    uint4 a;
    uint2 b;
  };

  __device__ __forceinline__ static uint32_t pair_bits(uint32_t code) {
    return ((code & 0x20u) << 10) | ((code & 0x1Fu) << 7);
  }
  __device__ __forceinline__ static int2 place(int i, int j) {
    return i == 1 ? make_int2(j, 2) : make_int2(i + (j >> 1), j & 1);
  }
  __device__ __forceinline__ static void load(Step& to, const uint4* at, int step) {
    to.a = __ldg(reinterpret_cast<const uint2*>(at + 64 * (step >> 1)) + (step & 1));
    to.b = __ldg(reinterpret_cast<const uint32_t*>(at + 32) + step);
  }
  __device__ __forceinline__ static void load(Half& to, const uint4* at, int half64) {
    to.a = __ldg(at + 64 * half64);
    to.b = __ldg(reinterpret_cast<const uint2*>(at + 32) + half64);
  }
  __device__ __forceinline__ static void pairs(Pairs& v, uint32_t w0, uint32_t w1, uint32_t w2) {
    constexpr uint32_t kAll = 0x8F808F80u;
    const uint32_t w[3] = {w0, w1, w2};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      v[j][0] = w[j] & kAll;
      v[j][1] = pick(w[j] << 1, w[j] << 5, 0x80008000u) & kAll;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const uint32_t low = pick(w[k] >> 3, w[k] << 7, 0x06000600u);
      v[3][k] = pick(__funnelshift_l(w2, w2, 14 + k), low, 0x88008800u) & kAll;
    }
  }
  __device__ __forceinline__ static void pairs(Pairs& v, const Step& from) {
    pairs(v, from.a.x, from.a.y, from.b);
  }
  __device__ __forceinline__ static void pairs(Pairs& v, const Half& from, int step) {
    if (step == 0) pairs(v, from.a.x, from.a.y, from.b.x);
    else pairs(v, from.a.z, from.a.w, from.b.y);
  }
};

__device__ __forceinline__ void mma(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0,
                                    uint32_t b1) {
  ONECAT_SM70_MMA_M8N8K4_F32(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], a0, a1, b0, b1);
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

struct Lane {
  int row;    // of the codes it brings
  int token;  // of the inputs it brings, among 8
  int sum_row;
  int sum_token;
  int exponent;  // of its row, a byte of 64 per block: the word, then the byte in it

  __device__ __forceinline__ explicit Lane(int lane) {
    const int q = (lane >> 2) & 3, h = lane >> 4, l = lane & 3;
    row = 8 * q + 4 * h + l;
    token = 4 * h + l;
    sum_row = 8 * q + 4 * h + (lane & 1);
    sum_token = lane & 2;
    exponent = row;
  }
  __device__ __forceinline__ int exponent_word() const { return exponent >> 2; }
  __device__ __forceinline__ int exponent_shift() const { return 8 * (exponent & 3); }
  __device__ __forceinline__ int row_of(int e) const { return sum_row + 2 * ((e >> 1) & 1); }
  __device__ __forceinline__ int token_of(int e) const {
    return sum_token + (e & 1) + 4 * (e >> 2);
  }
};

// The FP16 factor of a row, twice, for its scale, whose exponent is the lowest byte.
template <class Code>
__device__ __forceinline__ uint32_t row_scale(uint32_t e) {
  const uint32_t s = ((e & 0xFFu) - Code::kExponent) << 10;
  return s | (s << 16);
}

__device__ __forceinline__ uint32_t scale_pair(uint32_t a, uint32_t s) {
  uint32_t y;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(y) : "r"(a), "r"(s), "r"(0x80008000u));
  return y;
}

// ---- Decode ----

// Adds up what the warps of a CTA found for the rows of a tile and writes it as the part wants.
template <int W, int kTok>
__device__ __forceinline__ void write_sums(const PartK& q, const float (&sums)[W][kTok][kRows],
                                           int tile, int row0, int m, int warp, int lane) {
  const bool pairs = (q.flags & (kSwiglu | kPairSum)) != 0;
  const int64_t ldo = q.ldo;
  void* const out = q.out;
  const int64_t col = static_cast<int64_t>(tile) * (pairs ? 16 : 32) + lane;
  for (int row = warp; row < m; row += W) {
    float y = 0.0f;
#pragma unroll
    for (int w = 0; w < W; ++w) y += sums[w][row][lane];
    if (pairs) {
      const float other = __shfl_down_sync(0xFFFFFFFFu, y, 16);
      if (lane >= 16) continue;
      y = (q.flags & kSwiglu) ? silu(y) * other : y + other;
    }
    store(out, static_cast<int64_t>(row0 + row) * ldo + col, y, q.flags);
  }
}

// What a warp of a CTA adds to the sums of a tile for the tokens row0..row0 + m - 1.
template <class Code, int W, int TB>
__device__ __forceinline__ void decode_columns(const PartK& q, const Lane& at, int warp, int lane,
                                               int tile, int row0, int m, float (&acc)[TB][8]) {
  constexpr int kVecE = 32 * Code::kCodeVecs, kVecs = kVecE + kExpVecs;
  const int blocks = q.blocks;
  const int first = (warp * blocks) / W;
  const int mine = ((warp + 1) * blocks) / W - first;

  const uint4* pw = q.tiles + (static_cast<int64_t>(tile) * blocks + first) * kVecs;
  const uint4* px[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) {
    // Tokens that do not exist repeat the last one: nobody reads their sums.
    const int token = min(b * 8 + at.token, m - 1);
    px[b] = reinterpret_cast<const uint4*>(q.x + static_cast<int64_t>(row0 + token) * q.ldx +
                                           first * kCols);
  }

  // Half a block of codes and the inputs for its 32 columns, in registers.
  struct HalfBlock {
    typename Code::Half codes;
    uint4 x[TB][4];
    uint32_t e;
  };
  auto load = [&](HalfBlock& to, int half64) {
    Code::load(to.codes, pw + lane, half64);
    to.e = __ldg(reinterpret_cast<const uint32_t*>(pw + kVecE) + half64 * 8 + at.exponent_word());
#pragma unroll
    for (int b = 0; b < TB; ++b)
#pragma unroll
      for (int i = 0; i < 4; ++i) to.x[b][i] = __ldg(px[b] + half64 * 4 + i);
  };
  auto multiply = [&](const HalfBlock& from) {
    const uint32_t s = row_scale<Code>(from.e >> at.exponent_shift());
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      Pairs v;
      Code::pairs(v, from.codes, step);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t a0 = scale_pair(v[j][0], s), a1 = scale_pair(v[j][1], s);
#pragma unroll
        for (int b = 0; b < TB; ++b) {
          const uint4& x = from.x[b][2 * step + (j >> 1)];
          mma(acc[b], a0, a1, (j & 1) ? x.z : x.x, (j & 1) ? x.w : x.y);
        }
      }
    }
  };

  // One half is on its way while the other one is multiplied.
  if (mine <= 0) return;
  HalfBlock a, b;
  load(a, 0);
  for (int u = mine;;) {
    load(b, 1);
    multiply(a);
    pw += kVecs;
#pragma unroll
    for (int t = 0; t < TB; ++t) px[t] += kCols / 8;
    --u;
    if (u > 0) load(a, 0);
    multiply(b);
    if (u == 0) break;
  }
}

template <int W, int TB>
__global__ __launch_bounds__(W * 32, 2) void fp8_tiles_decode_kernel(const Params p) {
  constexpr int kTok = 8 * TB;
  __shared__ __align__(16) float sums[W][kTok][kRows];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const Lane at(lane);

  // Token blocks vary fastest: CTAs that share weights run together and hit L2.
  const int cta = static_cast<int>(blockIdx.y);
  const int part = find_part(p, cta);
  const int tile = cta - p.parts[part].first_cta;
  const int row0 = static_cast<int>(blockIdx.x) * kTok;
  const int m = min(kTok, p.m - row0);
  const bool six = (p.parts[part].flags & kSixBits) != 0;

  float acc[TB][8];
#pragma unroll
  for (int b = 0; b < TB; ++b)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[b][e] = 0.0f;
  if (six) decode_columns<E2M3, W, TB>(p.parts[part], at, warp, lane, tile, row0, m, acc);
  else decode_columns<E4M3, W, TB>(p.parts[part], at, warp, lane, tile, row0, m, acc);

  const float unit = six ? E2M3::kUnit : E4M3::kUnit;
#pragma unroll
  for (int b = 0; b < TB; ++b)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      sums[warp][b * 8 + at.token_of(e)][at.row_of(e)] = acc[b][e] * unit;
  __syncthreads();
  write_sums(p.parts[part], sums, tile, row0, m, warp, lane);
}

// The same for up to 8 tokens in smaller steps.
template <class Code, int W>
__device__ __forceinline__ void decode_quarters(const PartK& q, const Lane& at, int warp, int lane,
                                                int tile, int m, float (&acc)[8]) {
  constexpr int kVecE = 32 * Code::kCodeVecs, kVecs = kVecE + kExpVecs;
  const int blocks = q.blocks;
  const int first = (warp * blocks) / W;
  const int quarters = 4 * (((warp + 1) * blocks) / W - first);
  const uint4* const pw = q.tiles + (static_cast<int64_t>(tile) * blocks + first) * kVecs;
  const uint4* const px = reinterpret_cast<const uint4*>(
      q.x + static_cast<int64_t>(min(at.token, m - 1)) * q.ldx + first * kCols);

  // The codes of 16 columns, the exponents of their half and the inputs, in registers.
  struct QuarterBlock {
    typename Code::Step codes;
    uint4 x[2];
    uint32_t e;
  };
  auto load = [&](QuarterBlock& to, int u) {
    const uint4* const block = pw + (u >> 2) * kVecs;
    Code::load(to.codes, block + lane, u & 3);
    to.e = __ldg(reinterpret_cast<const uint32_t*>(block + kVecE) + ((u >> 1) & 1) * 8 +
                 at.exponent_word());
    to.x[0] = __ldg(px + 2 * u);
    to.x[1] = __ldg(px + 2 * u + 1);
  };
  auto multiply = [&](const QuarterBlock& from) {
    const uint32_t s = row_scale<Code>(from.e >> at.exponent_shift());
    Pairs v;
    Code::pairs(v, from.codes);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4& x = from.x[j >> 1];
      mma(acc, scale_pair(v[j][0], s), scale_pair(v[j][1], s), (j & 1) ? x.z : x.x,
          (j & 1) ? x.w : x.y);
    }
  };

  // Two quarters are on their way while a third one is multiplied.
  if (quarters <= 0) return;
  QuarterBlock ring[3];
  load(ring[0], 0);
  load(ring[1], 1);
  for (int u = 0; u < quarters;) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      if (u + 2 < quarters) load(ring[(i + 2) % 3], u + 2);
      multiply(ring[i]);
      if (++u >= quarters) break;
    }
  }
}

// Small enough for three CTAs per SM, so that 240 tiles run at once.
template <int W>
__global__ __launch_bounds__(W * 32, 3) void fp8_tiles_decode_many_kernel(const Params p) {
  __shared__ __align__(16) float sums[W][8][kRows];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const Lane at(lane);

  const int cta = static_cast<int>(blockIdx.y);
  const int part = find_part(p, cta);
  const int tile = cta - p.parts[part].first_cta;
  const bool six = (p.parts[part].flags & kSixBits) != 0;
  float acc[8] = {};
  if (six) decode_quarters<E2M3, W>(p.parts[part], at, warp, lane, tile, p.m, acc);
  else decode_quarters<E4M3, W>(p.parts[part], at, warp, lane, tile, p.m, acc);

  const float unit = six ? E2M3::kUnit : E4M3::kUnit;
#pragma unroll
  for (int e = 0; e < 8; ++e) sums[warp][at.token_of(e)][at.row_of(e)] = acc[e] * unit;
  __syncthreads();
  write_sums(p.parts[part], sums, tile, 0, p.m, warp, lane);
}

// ---- Prefill ----

// The sums of a warp's tile for the tokens row0..row0 + m - 1. A warp without a tile brings inputs.
// A stage holds the inputs of 64 tokens for the columns that share a scale: one uint4 per thread.
template <class Code, int G, int kStage>
__device__ __forceinline__ void prefill_tile(const PartK& q, uint4 (&stages)[2][kStage],
                                             const Lane& at, int tid, int tile, bool live, int row0,
                                             int m, float (&acc)[G][8]) {
  constexpr int kVecE = 32 * Code::kCodeVecs, kVecs = kVecE + kExpVecs;
  const int lane = tid & 31;
  const int blocks = q.blocks;
  const uint4* pw = q.tiles + (live ? static_cast<int64_t>(tile) * blocks * kVecs : 0);
  const int token = tid >> 2;
  const uint4* px = reinterpret_cast<const uint4*>(
      q.x + static_cast<int64_t>(row0 + min(token, m - 1)) * q.ldx) + (tid & 3);
  // Eight tokens lie in different banks, whichever quarter of the columns they are read for.
  const int to = token * 4 + ((tid & 3) ^ ((token >> 1) & 3));
  const int swizzle = (at.token >> 1) & 3;

  uint4 next_x;
  typename Code::Half next;
  uint32_t next_e;
  auto load = [&](int half64) {
    next_x = __ldg(px + half64 * 4);
    Code::load(next, pw + lane, half64);
    next_e = __ldg(reinterpret_cast<const uint32_t*>(pw + kVecE) + half64 * 8 +
                   at.exponent_word());
  };
  load(0);
  for (int u = 0; u < 2 * blocks; ++u) {
    // The other stage is still read until this barrier, this one was until the last one.
    const uint4* const stage = stages[u & 1];
    stages[u & 1][to] = next_x;
    uint32_t a[8][2];
    const uint32_t s = row_scale<Code>(next_e >> at.exponent_shift());
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      Pairs v;
      Code::pairs(v, next, step);
#pragma unroll
      for (int i = 0; i < 8; ++i) a[4 * step + (i >> 1)][i & 1] = scale_pair(v[i >> 1][i & 1], s);
    }
    if (u & 1) {
      pw += kVecs;
      px += kCols / 8;
    }
    if (u + 1 < 2 * blocks) load((u + 1) & 1);
    __syncthreads();
    if (!live) continue;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 x = stage[(g * 8 + at.token) * 4 + (i ^ swizzle)];
        mma(acc[g], a[2 * i][0], a[2 * i][1], x.x, x.y);
        mma(acc[g], a[2 * i + 1][0], a[2 * i + 1][1], x.z, x.w);
      }
  }
}

template <int W, int G>
__global__ __launch_bounds__(W * 32, 2) void fp8_tiles_prefill_kernel(const Params p) {
  constexpr int kTok = 8 * G;
  constexpr int kStage = kTok * 4;
  static_assert(W * 32 == kStage, "every thread carries one uint4 of the inputs");
  __shared__ __align__(16) uint4 stages[2][kStage];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const Lane at(lane);

  const int cta = static_cast<int>(blockIdx.y);
  const int part = find_part(p, cta);
  const int flags = p.parts[part].flags;
  const int tile = (cta - p.parts[part].first_cta) * W + (tid >> 5);
  const bool live = tile < p.parts[part].num_tiles;
  const int row0 = static_cast<int>(blockIdx.x) * kTok;
  const int m = min(kTok, p.m - row0);
  const bool six = (flags & kSixBits) != 0;

  float acc[G][8];
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[g][e] = 0.0f;
  if (six) prefill_tile<E2M3>(p.parts[part], stages, at, tid, tile, live, row0, m, acc);
  else prefill_tile<E4M3>(p.parts[part], stages, at, tid, tile, live, row0, m, acc);
  if (!live) return;

  const float unit = six ? E2M3::kUnit : E4M3::kUnit;
  const bool pairs = (flags & (kSwiglu | kPairSum)) != 0;
  const int64_t ldo = p.parts[part].ldo;
  void* const out = p.parts[part].out;
#pragma unroll
  for (int g = 0; g < G; ++g) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int t = g * 8 + at.token_of(e);
      const int r = at.row_of(e);
      float y = acc[g][e] * unit;
      const int64_t line = static_cast<int64_t>(row0 + t) * ldo;
      if (pairs) {
        const float other = __shfl_down_sync(0xFFFFFFFFu, y, 8);  // the row 16 further on
        if ((lane & 8) != 0 || t >= m) continue;
        y = (flags & kSwiglu) ? silu(y) * other : y + other;
        store(out, line + static_cast<int64_t>(tile) * 16 + r, y, flags);
      } else if (t < m) {
        store(out, line + static_cast<int64_t>(tile) * 32 + r, y, flags);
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

// Word t of a step: what Code::pairs takes apart. `pair(j, f, half)` gives the code of that place
// in the pair [j][f] of the step's 16 columns.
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
  constexpr int kVecE = 32 * Code::kCodeVecs;
  __shared__ __align__(16) uint4 smem[kVecE + kExpVecs];
  const uint8_t* const codes = reinterpret_cast<const uint8_t*>(smem);
  const uint8_t* const exps = codes + kVecE * 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int row = Lane(tid & 31).row;
  for (int64_t b = blockIdx.x; b < blocks; b += gridDim.x) {
    uint4* const block = tiles + b * (kVecE + kExpVecs);
    smem[tid] = block[tid];
    if (tid < kExpVecs) smem[kVecE + tid] = block[kVecE + tid];
    __syncthreads();
    uint32_t w[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int2 step_word = Code::place(tid >> 5, n);
      w[n] = lane_word<Code>(step_word.y, [&](int j, int f, int half) {
        return code_at<Code>(codes, row, 16 * step_word.x + 4 * j + 2 * f + half);
      });
    }
    uint32_t e[4] = {0u, 0u, 0u, 0u};
    if (tid < kExpVecs) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int at = tid * 16 + j;
        e[j >> 2] |= static_cast<uint32_t>(exps[(at & 31) * 2 + (at >> 5)]) << (8 * (j & 3));
      }
    }
    __syncthreads();
    block[tid] = make_uint4(w[0], w[1], w[2], w[3]);
    if (tid < kExpVecs) block[kVecE + tid] = make_uint4(e[0], e[1], e[2], e[3]);
    __syncthreads();
  }
}

inline dim3 grid_of(const Params& p, int tokens, int ctas) {
  return dim3(static_cast<unsigned int>((p.m + tokens - 1) / tokens),
              static_cast<unsigned int>(ctas));
}

template <int W, int TB>
OnecatStatus launch_decode(const Params& p, int ctas, cudaStream_t stream) {
  fp8_tiles_decode_kernel<W, TB><<<grid_of(p, 8 * TB, ctas), W * 32, 0, stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_gemm_fp8_tiles");
}

template <int W>
OnecatStatus launch_decode_many(const Params& p, int ctas, cudaStream_t stream) {
  fp8_tiles_decode_many_kernel<W><<<grid_of(p, 8, ctas), W * 32, 0, stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_gemm_fp8_tiles");
}

template <int W, int G>
OnecatStatus launch_prefill(const Params& p, int ctas, cudaStream_t stream) {
  fp8_tiles_prefill_kernel<W, G><<<grid_of(p, 8 * G, ctas), W * 32, 0, stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_gemm_fp8_tiles");
}

}  // namespace onecat::fp8_tiles
