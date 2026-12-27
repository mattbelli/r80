// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Attention: sparse MLA in the latent space over 4-bit context rows on SM80, up to 24 heads.
//
// The queries come multiplied by the key half of kv_b and the transform of the rows, so all heads share one key row.
// The latent values are the attention values too (the caller applies the value half of kv_b).
//
// A CTA serves one query token, or one split of its list, with all heads, in steps of 128 rows. Three steps are under
// way at a time, so that the tensor cores do not wait for memory:
//   step i + 1: cp.async brings its rows to shared memory in whole cache lines.
//   step i:     a warp scores 16 keys for all heads. The latent query waits in registers as INT8 cut into two planes of
//               4 bits, for mma.m16n8k64 u4 x s4 and u4 x u4; the rotary one takes mma.m16n8k32 u8 x s8.
//   step i - 1: a warp sums 64 latent values for all heads: 4-bit values as FP16 denormals (u * 2^-24 from the low
//               half of a byte, u * 2^-20 from the high one) times FP16 weights, mma.m16n8k16.
// The weights are 2^(score - ref) with a reference per head that stays unless a score passes it by kMargin. Then, and
// where rows come in pairs, the step takes a slow path through the largest score of the block.
// In an MMA a lane has the rows g and g + 8 of A, the column g of B and the results (g, g + 8) x (2t, 2t + 1), with
// g = lane / 4 and t = lane % 4.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include <utility>

#include "../common/sm80_mma_compat.cuh"
#include "mla_sparse_common.cuh"

namespace onecat::mla_sparse {

constexpr int kSms = 126;
constexpr int kCarveout = 92;
constexpr int kGroups = 3;  // of 8 heads
constexpr int kHeads = 8 * kGroups;
constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kOwn = kHeads / kWarps;  // queries that a warp converts
constexpr int kTiles = kStep / 16;
constexpr int kLatentPieces = 8;  // of 64 values in a query and a row, then two rotary ones of 32 values
constexpr int kPieces = kLatentPieces + 2;
constexpr int kRowWords = 84;  // a row in shared memory: 64 latent words, 16 rotary ones, a gap against bank conflicts
constexpr float kMagic = 12582912.0f;  // 1.5 * 2^23: an integer added to its bits is added to its value
constexpr int32_t kMagicBits = 0x4B400000;

// Where a lane finds its part of a piece of the latent query: turned with the piece, so that the words that a lane
// stores for four pieces lie in different banks.
__device__ __forceinline__ int query_place(int piece, int lane) { return (lane + 8 * piece) & 31; }

struct alignas(16) Smem {
  uint32_t rows[3][kStep][kRowWords];  // the third place has the query until it is in registers
  uint2 weight[2][kTiles][kGroups][32];
  float2 scale[2][kStep];
  int32_t row[2][kStep];
  // {kMagic + 7.5 * sum of the latent query, rotary / latent unit of the query, latent unit in log2 of the softmax,
  //  kMagic + 128 * sum of the rotary query}
  float4 head[kHeads];
  float top[kHeads][kWarps];
  float2 sums[kHeads][kWarps];
  float2 total[kHeads];
  int32_t mark;  // 1 + the last step with a score far above its reference

  // Piece i of the latent query: [2 * i] the high halves, [2 * i + 1] the low ones. Then the two rotary pieces.
  __device__ __forceinline__ uint2* query(int piece, int group) {
    return reinterpret_cast<uint2*>(rows[2]) + (piece * kGroups + group) * 32;
  }
};

#define ONECAT_MLA_SPARSE_IMMA(name, type)                                                                         \
  __device__ __forceinline__ void name(int32_t(&c)[4], const uint32_t(&a)[4], uint2 b) {                           \
    asm volatile("mma.sync.aligned." type " {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"       \
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])                                                  \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));                                \
  }
ONECAT_MLA_SPARSE_IMMA(mma_high, "m16n8k64.row.col.s32.u4.s4.s32")
ONECAT_MLA_SPARSE_IMMA(mma_low, "m16n8k64.row.col.s32.u4.u4.s32")
ONECAT_MLA_SPARSE_IMMA(mma_rotary, "m16n8k32.row.col.s32.u8.s8.s32")
#undef ONECAT_MLA_SPARSE_IMMA

__device__ __forceinline__ void mma_sum(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint2 b) {
  onecat::sm80::mma_m16n8k16_f16_f32(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b.x, b.y, c[0], c[1], c[2], c[3]);
}

template <int kOffset>
__device__ __forceinline__ void copy_16(uint32_t to, const void* from) {
  asm volatile("cp.async.ca.shared.global [%0 + %2], [%1], 16;" ::"r"(to), "l"(from), "n"(kOffset) : "memory");
}

__device__ __forceinline__ void wait_for_copies() {
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template <int kOffset>
__device__ __forceinline__ void load_a(uint32_t (&a)[4], uint32_t from) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4 + %5];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(from), "n"(kOffset));
}

__device__ __forceinline__ uint32_t max2(uint32_t a, uint32_t b) {
  uint32_t y;
  asm("max.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b));
  return y;
}

__device__ __forceinline__ uint32_t fma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t y;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(c));
  return y;
}

__device__ __forceinline__ float about_1_over(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Joins every value of `x` over the lanes. A shuffle takes 26 cycles, but one can start in each of them: those of all
// values go out before the first one is waited for.
template <int kFirst, int kLast, int kCount, class T, class Join>
__device__ __forceinline__ void over_lanes(T (&x)[kCount], Join&& join) {
#pragma unroll
  for (int d = kFirst; d < kLast; d <<= 1) {
    T other[kCount];
#pragma unroll
    for (int i = 0; i < kCount; ++i) other[i] = __shfl_xor_sync(0xFFFFFFFFu, x[i], d);
#pragma unroll
    for (int i = 0; i < kCount; ++i) x[i] = join(x[i], other[i]);
  }
}

using RawQueries = uint4[kOwn][3];

__device__ __forceinline__ void load_queries(const AttentionParams& p, RawQueries& raw, int32_t tok, int warp,
                                             int lane) {
#pragma unroll
  for (int k = 0; k < kOwn; ++k) {
    const int h = kOwn * warp + k;
    const uint4* at = p.q + (static_cast<int64_t>(tok) * p.heads + h) * ((kLatent + kRotary) / 8) + lane;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    raw[k][0] = h < p.heads ? __ldg(at) : zero;
    raw[k][1] = h < p.heads ? __ldg(at + 32) : zero;
    raw[k][2] = h < p.heads && lane < kRotary / 8 ? __ldg(at + 64) : zero;
  }
}

// Three queries of the warp to INT8, one scale for the latent values and one for the rotary ones. Eight neighboring
// latent values make one word of each plane, 0..3 in the even places and 4..7 in the odd ones, like those of the rows.
// Two values per instruction: 1536 + a small integer in FP16 has the integer in its low byte. Values below 2^-7 are
// multiplied by 2^8 before that.
template <class Sm>
__device__ __forceinline__ void convert_queries(const AttentionParams& p, Sm& sm, const RawQueries& raw, int warp,
                                                int lane) {
  constexpr uint32_t kMagic2 = 0x66006600u, kZero2 = 0x80008000u, kNoSign2 = 0x7FFF7FFFu;
  constexpr int kLatentWords = 8, kWords = 12;
  uint32_t q[kOwn][kWords], tops[kOwn], factor[kOwn][2], first[kOwn][2];
  float unit[kOwn][2];
  int32_t sums[kOwn];
#pragma unroll
  for (int k = 0; k < kOwn; ++k) {
    uint32_t top[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      uint32_t* const w = q[k] + 4 * a;
      w[0] = raw[k][a].x, w[1] = raw[k][a].y, w[2] = raw[k][a].z, w[3] = raw[k][a].w;
      top[a] = max2(max2(w[0] & kNoSign2, w[1] & kNoSign2), max2(w[2] & kNoSign2, w[3] & kNoSign2));
    }
    top[0] = max2(top[0], top[1]);
    tops[k] = max2(__byte_perm(top[0], top[2], 0x5410u), __byte_perm(top[0], top[2], 0x7632u));
  }
  over_lanes<1, 32>(tops, [](uint32_t a, uint32_t b) { return max2(a, b); });
#pragma unroll
  for (int i = 0; i < 2 * kOwn; ++i) {
    const float top = half_at(tops[i >> 1], i & 1), before = top < 0.0078125f ? 256.0f : 1.0f;
    const uint32_t bits = half2_bits(fminf(127.0f * about_1_over(fmaxf(top * before, 1e-6f)), 65504.0f), 0.0f);
    factor[i >> 1][i & 1] = bits | bits << 16;
    first[i >> 1][i & 1] = top < 0.0078125f ? 0x5C005C00u : 0x3C003C00u;
    unit[i >> 1][i & 1] = half_at(bits, 0) * before;
  }
#pragma unroll
  for (int k = 0; k < kOwn; ++k) {
    uint32_t sum = 0u, sum_r = 0u;
#pragma unroll
    for (int i = 0; i < kWords; ++i) {
      const int part = i < kLatentWords ? 0 : 1;
      q[k][i] = fma2(fma2(q[k][i], first[k][part], kZero2), factor[k][part], kMagic2);
      if (part == 0) sum += q[k][i];
      else sum_r += q[k][i];
    }
    // Two sums of 16 bits per word, then both sums of the lane in one word: 14 bits and 18 bits, with signs.
    const auto fold = [](uint32_t w) {
      const int32_t low = static_cast<int16_t>(w);
      return low + (static_cast<int32_t>(w - static_cast<uint32_t>(low)) >> 16);
    };
    sums[k] = fold(sum - 8u * kMagic2) + (lane < kRotary / 8 ? fold(sum_r - 4u * kMagic2) * (1 << 18) : 0);
  }
#pragma unroll
  for (int k = 0; k < kOwn; ++k) {
    const int h = kOwn * warp + k, group = h >> 3, column = h & 7;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const uint32_t* const w = q[k] + 4 * a;
      const uint32_t b0 = __byte_perm(w[0], w[1], 0x6420u), b1 = __byte_perm(w[2], w[3], 0x6420u);
      if (a < 2) {
        const int word = 32 * a + lane, piece = word >> 3, half = (word >> 2) & 1;
        const int at = query_place(piece, 4 * column + (word & 3));
        const uint32_t high = ((b0 >> 4) & 0x0F0F0F0Fu) | (b1 & 0xF0F0F0F0u);
        const uint32_t low = (b0 & 0x0F0F0F0Fu) | ((b1 << 4) & 0xF0F0F0F0u);
        reinterpret_cast<uint32_t*>(sm.query(2 * piece, group) + at)[half] = high;
        reinterpret_cast<uint32_t*>(sm.query(2 * piece + 1, group) + at)[half] = low;
      } else if (lane < kRotary / 8) {
        uint2* to = sm.query(2 * kLatentPieces + (lane >> 2), group) + 4 * column + 2 * (lane & 1);
        reinterpret_cast<uint32_t*>(to)[(lane >> 1) & 1] = b0;
        reinterpret_cast<uint32_t*>(to + 1)[(lane >> 1) & 1] = b1;
      }
    }
  }
  over_lanes<1, 32>(sums, [](int32_t a, int32_t b) { return a + b; });
#pragma unroll
  for (int k = 0; k < kOwn; ++k) {
    const int32_t all = (sums[k] << 14) >> 14, all_r = (sums[k] - all) >> 18;
    if (lane == k) {
      sm.head[kOwn * warp + k] =
          make_float4(kMagic + rintf(7.5f * static_cast<float>(all)), unit[k][0] * about_1_over(unit[k][1]),
                      p.score_scale * about_1_over(unit[k][0]), kMagic + 128.0f * static_cast<float>(all_r));
    }
  }
}

template <bool kSplits>
__global__ __launch_bounds__(kThreads, 1) void mla_sparse_int4_kernel(AttentionParams p) {
  extern __shared__ uint4 smem[];
  Smem& sm = *reinterpret_cast<Smem*>(smem);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int key = tid >> 1;  // of a step: each has two threads for its number and scale
  const bool even = (tid & 1) == 0;
  const int32_t tok = static_cast<int32_t>(blockIdx.x), split = static_cast<int32_t>(blockIdx.y);
  RawQueries raw;
  load_queries(p, raw, tok, warp, lane);
  const Share share = share_of(p, tok, split);
  const int first = share.first, last = share.last;

  const auto row_of = [&](int step) {
    const int j = step * kStep + key;
    return step < last && j < share.total ? __ldg(share.list + j) : -1;
  };
  // An instruction of a warp copies two rows of latent values or eight rotary ones.
  const auto copy_piece = [&]<int kPiece>(int step) {
    if constexpr (kPiece < kLatentPieces) {
      constexpr int kAt = 2 * kPiece;
      const int at = 16 * warp + (lane >> 4), c = lane & 15;
      const uint32_t to = onecat::sm80::smem_u32(sm.rows[(step - first) % 3][at]) + 16 * c;
      copy_16<kAt * 4 * kRowWords>(to, p.rows.latent + static_cast<int64_t>(sm.row[step & 1][at + kAt]) * 16 + c);
    } else {
      constexpr int kAt = 8 * (kPiece - kLatentPieces);
      const int at = 16 * warp + (lane >> 2), c = lane & 3;
      const uint32_t to = onecat::sm80::smem_u32(sm.rows[(step - first) % 3][at]) + 16 * c;
      const uint4* const from = p.rows.rotary + static_cast<int64_t>(sm.row[step & 1][at + kAt]) * 4 + c;
      copy_16<kAt * 4 * kRowWords + kLatent / 2>(to, from);
    }
  };

  int32_t row_next = row_of(first), row_after = row_of(first + 1);
  if (even) sm.row[first & 1][key] = max(row_next, 0);
  const float2 scale_next = row_next >= 0 ? __ldg(p.rows.scales + row_next) : make_float2(0.0f, 0.0f);
  __syncthreads();
  const auto copy_all = [&]<int... kPiece>(std::integer_sequence<int, kPiece...>) {
    (copy_piece.template operator()<kPiece>(first), ...);
  };
  copy_all(std::make_integer_sequence<int, kPieces>{});
  convert_queries(p, sm, raw, warp, lane);
  if (tid == 0) sm.mark = 0;
  if (even) {
    sm.scale[first & 1][key] = scale_next;
    sm.row[(first + 1) & 1][key] = max(row_after, 0);
  }
  wait_for_copies();
  __syncthreads();

  uint2 q_high[kLatentPieces][kGroups], q_low[kLatentPieces][kGroups], q_rotary[2][kGroups];
#pragma unroll
  for (int i = 0; i < kLatentPieces; ++i) {
#pragma unroll
    for (int G = 0; G < kGroups; ++G) {
      q_high[i][G] = sm.query(2 * i, G)[query_place(i, lane)];
      q_low[i][G] = sm.query(2 * i + 1, G)[query_place(i, lane)];
    }
  }
  float ref[kGroups][2];  // of the heads 2t and 2t + 1 of a group
#pragma unroll
  for (int G = 0; G < kGroups; ++G) {
    q_rotary[0][G] = sm.query(2 * kLatentPieces, G)[lane];
    q_rotary[1][G] = sm.query(2 * kLatentPieces + 1, G)[lane];
    ref[G][0] = ref[G][1] = -INFINITY;
  }
  // Sums over the keys that this lane weighed: of the weights, and of the weights times the scales of their rows.
  float p_sum[kGroups][2] = {}, w_sum[kGroups][2] = {};
  // o[i][G]: values 8c + i and 8c + 4 + i of the heads 2t and 2t + 1, with word c = 8 * warp + g.
  float o[4][kGroups][4] = {};
  const float unit = p.unit;

  // Scores of `step`, sums of the step before it, copies for the one behind it.
  const auto phase = [&]<bool kScore, bool kSum>(int step) {
    const int buf = step & 1;
    float2 scale_after = make_float2(0.0f, 0.0f);
    int32_t row_far = -1;
    if (kScore) {
      if (row_after >= 0) scale_after = __ldg(p.rows.scales + row_after);
      row_far = row_of(step + 2);
    }
    // Results of the MMAs: [G][2 * m + e] has the key g + 8m of this warp and the head 2t + e.
    int32_t high[kGroups][4], low[kGroups][4], rotary[kGroups][4];
    float score[kGroups][2][2], weight[kGroups][2][2], lift[2], most = -INFINITY;
    float2 scale[2];
#pragma unroll
    for (int i = 0; i < 4 * kGroups; ++i) {
      high[i >> 2][i & 3] = 0;
      low[i >> 2][i & 3] = rotary[i >> 2][i & 3] = kMagicBits;
    }
    const uint32_t keys_at =
        onecat::sm80::smem_u32(sm.rows[(step - first) % 3][16 * warp + (lane & 15)]) + 16 * (lane >> 4);
    const auto score_piece = [&]<int kPiece>() {
      uint32_t a[4];
      load_a<32 * kPiece>(a, keys_at);
#pragma unroll
      for (int G = 0; G < kGroups; ++G) {
        if constexpr (kPiece < kLatentPieces) {
          mma_high(high[G], a, q_high[kPiece][G]);
          mma_low(low[G], a, q_low[kPiece][G]);
        } else {
          mma_rotary(rotary[G], a, q_rotary[kPiece - kLatentPieces][G]);
        }
      }
    };
    const auto weigh = [&](int G) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int e = i >> 1, m = i & 1;
        const float d = score[G][e][m] - ref[G][e];
        most = fmaxf(most, d);
        weight[G][e][m] = fast_exp2(d);
        const uint32_t bits = (__float_as_uint(weight[G][e][m] * lift[m]) + 0x1000u) >> 13;
        uint16_t* const to = reinterpret_cast<uint16_t*>(&sm.weight[buf][warp][G][4 * (2 * t + e) + (g >> 1)]);
        to[2 * m + (g & 1)] = static_cast<uint16_t>(bits);
      }
    };
    const auto finish_scores = [&](int G) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float4 head = sm.head[8 * G + 2 * t + e];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          const float latent = __int_as_float(16 * high[G][2 * m + e] + low[G][2 * m + e]) - head.x;
          const float turned = __int_as_float(rotary[G][2 * m + e]) - head.w;
          const float all = latent + turned * (head.y * scale[m].y);
          score[G][e][m] = scale[m].x > 0.0f ? all * (head.z * scale[m].x) : kNoScore;
        }
      }
      weigh(G);
    };
    // Four values of the keys 2t, 2t + 1, 2t + 8, 2t + 9 of a tile, and the weights of its keys.
    uint32_t v[4], v_next[4];
    uint2 b[kGroups], b_next[kGroups];
    const uint32_t(*const values)[kRowWords] = sm.rows[(step + 2 - first) % 3];
    const auto fetch = [&](int tile, uint32_t(&to)[4], uint2(&w)[kGroups]) {
#pragma unroll
      for (int m = 0; m < 4; ++m) to[m] = values[16 * tile + 2 * t + 8 * (m >> 1) + (m & 1)][8 * warp + g];
#pragma unroll
      for (int G = 0; G < kGroups; ++G) w[G] = sm.weight[buf ^ 1][tile][G][lane];
    };
    if constexpr (kSum) fetch(0, v, b);
    // An eighth of a phase: two pieces of the scores or the softmax of 8 heads, and the sums of 16 keys.
    const auto tile_of = [&]<int kTile>() {
      constexpr int kScoreTiles = kPieces / 2;
      static_assert(kScoreTiles + kGroups == kTiles);
      if constexpr (kScore && kTile < kScoreTiles) {
        if (step + 1 < last) {
          copy_piece.template operator()<2 * kTile>(step + 1);
          copy_piece.template operator()<2 * kTile + 1>(step + 1);
        }
      }
      if constexpr (kSum && kTile + 1 < kTiles) fetch(kTile + 1, v_next, b_next);
      if constexpr (kScore && kTile < kScoreTiles) {
        score_piece.template operator()<2 * kTile>();
        score_piece.template operator()<2 * kTile + 1>();
      }
      if constexpr (kScore && kTile + 1 == kScoreTiles) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          scale[m] = sm.scale[buf][16 * warp + 8 * m + g];
          lift[m] = fminf(scale[m].x * unit, kMostUnits) * kLift;
        }
      }
      if constexpr (kScore && kTile >= kScoreTiles) finish_scores(kTile - kScoreTiles);
      if constexpr (kSum) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t pick = 0x4400u + 0x1111u * i;
          const uint32_t x = __byte_perm(v[0], v[1], pick), y = __byte_perm(v[2], v[3], pick);
#pragma unroll
          for (int G = 0; G < kGroups; ++G) {
            mma_sum(o[i][G], x & 0x000F000Fu, x & 0x00F000F0u, y & 0x000F000Fu, y & 0x00F000F0u, b[G]);
          }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) v[m] = v_next[m];
#pragma unroll
        for (int G = 0; G < kGroups; ++G) b[G] = b_next[G];
      }
    };
    const auto all_tiles = [&]<int... kTile>(std::integer_sequence<int, kTile...>) {
      (tile_of.template operator()<kTile>(), ...);
    };
    all_tiles(std::make_integer_sequence<int, kTiles>{});
    if constexpr (kScore) {
      if (most > kMargin) sm.mark = step + 1;
      if (even) {
        sm.scale[buf ^ 1][key] = scale_after;
        sm.row[buf][key] = max(row_far, 0);
      }
      row_after = row_far;
      wait_for_copies();
      __syncthreads();
      const bool pairs = step * kStep < share.paired;
      bool twin[2] = {false, false};
      if (sm.mark == step + 1 || pairs) {
        // A pair has the sum of its two scores, in both places.
#pragma unroll
        for (int m = 0; m < 2; ++m) twin[m] = step * kStep + 16 * warp + 8 * m + g < share.paired;
#pragma unroll
        for (int i = 0; i < 2 * kGroups; ++i) {
          const int G = i >> 1, e = i & 1;
#pragma unroll
          for (int m = 0; m < 2; ++m) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, score[G][e][m], 4);
            if (twin[m]) score[G][e][m] += other;
          }
          float top = fmaxf(score[G][e][0], score[G][e][1]);
#pragma unroll
          for (int d = 4; d < 32; d <<= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, d));
          if (g == 0) sm.top[8 * G + 2 * t + e][warp] = top;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2 * kGroups; ++i) {
          const int G = i >> 1, e = i & 1;
          float top = -INFINITY;
          for (int w = 0; w < kWarps; ++w) top = fmaxf(top, sm.top[8 * G + 2 * t + e][w]);
          if (top > ref[G][e] + kMargin) {
            const float keep = fast_exp2(ref[G][e] - top);
            ref[G][e] = top;
            p_sum[G][e] *= keep;
            w_sum[G][e] *= keep;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              o[j][G][e] *= keep;
              o[j][G][2 + e] *= keep;
            }
          }
        }
#pragma unroll
        for (int G = 0; G < kGroups; ++G) weigh(G);
        __syncthreads();
      }
#pragma unroll
      for (int i = 0; i < 4 * kGroups; ++i) {
        const int G = i >> 2, e = (i >> 1) & 1, m = i & 1;
        w_sum[G][e] += weight[G][e][m] * lift[m];
        if (!(twin[m] && (g & 1) != 0)) p_sum[G][e] += weight[G][e][m];
      }
    }
  };
  if (first < last) phase.template operator()<true, false>(first);
  for (int step = first + 1; step < last; ++step) phase.template operator()<true, true>(step);
  if (first < last) phase.template operator()<false, true>(last);

  // Sums over all keys: within a warp, then over the warps.
#pragma unroll
  for (int i = 0; i < 2 * kGroups; ++i) {
    float &a = p_sum[i >> 1][i & 1], &w = w_sum[i >> 1][i & 1];
#pragma unroll
    for (int d = 4; d < 32; d <<= 1) {
      a += __shfl_xor_sync(0xFFFFFFFFu, a, d);
      w += __shfl_xor_sync(0xFFFFFFFFu, w, d);
    }
    if (g == 0) sm.sums[8 * (i >> 1) + 2 * t + (i & 1)][warp] = make_float2(a, w);
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < kHeads / kWarps; ++r) {
    const int head = kHeads / kWarps * warp + r;
    float2 f = lane < kWarps ? sm.sums[head][lane] : make_float2(0.0f, 0.0f);
#pragma unroll
    for (int d = 1; d < kWarps; d <<= 1) {
      f.x += __shfl_xor_sync(0xFFFFFFFFu, f.x, d);
      f.y += __shfl_xor_sync(0xFFFFFFFFu, f.y, d);
    }
    if (lane == 0) sm.total[head] = f;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2 * kGroups; ++i) {
    const int G = i >> 1, e = i & 1, head = 8 * G + 2 * t + e;
    if (head >= p.heads) continue;
    const float2 all = sm.total[head];
    // The weights had the size kLift / kDown and the values 2^-24 or 2^-20, less 7.5 units each.
    const float f = all.x > 0.0f ? 1.0f / (unit * all.x) : 0.0f, zero = (7.5f / kLift) * all.y * f;
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[j] = o[j][G][e] * (f * (16777216.0f * kDown / kLift)) - zero;
      x[4 + j] = o[j][G][2 + e] * (f * (1048576.0f * kDown / kLift)) - zero;
    }
    write_out<kSplits>(p, tok, split, head, 8 * warp + g, x);
    if (kSplits && tid < 4) write_lse(p, tok, split, head, ref[G][e], all.x);
  }
}

}  // namespace onecat::mla_sparse
