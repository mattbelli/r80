// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Attention: sparse MLA over 4-bit context rows on SM80 for a few tokens at a time.
//
// The same sums as mla_sparse_int4_kernel, for steps so short that every block can have its share of a list at once:
// 16 * kWide rows, one warp per 16 rows for the scores, then one per 64 values for the sums. Almost all the time of
// such a block is waiting, so it waits for every kind of thing once: a thread asks for all that depends on nothing
// else at the start (counts, its row numbers, queries), a warp starts the shuffles of all its heads together, and the
// reference of the weights is the largest score itself, found in one place.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include "mla_sparse_int4.cuh"

namespace onecat::mla_sparse {

template <int kWide>
struct alignas(16) SmemOnce {
  uint32_t rows[16 * kWide][kRowWords];
  uint2 queries[(2 * kLatentPieces + 2) * kGroups][32];
  uint2 weight[kWide][kGroups][32];
  float4 head[kHeads];  // as in Smem
  float top[kHeads][kWide];
  float ref[kHeads];
  float2 sums[kHeads][kWide];
  float2 total[kHeads];

  __device__ __forceinline__ uint2* query(int piece, int group) { return queries[piece * kGroups + group]; }
};

// The list has a multiple of 16 entries and starts at a multiple of 16 bytes.
template <int kWide>
__global__ __launch_bounds__(32 * kWide, 1) void mla_sparse_int4_once_kernel(AttentionParams p) {
  using Sm = SmemOnce<kWide>;
  extern __shared__ uint4 smem[];
  Sm& sm = *reinterpret_cast<Sm*>(smem);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int upper = lane >> 4, c16 = lane & 15;
  const int32_t tok = static_cast<int32_t>(blockIdx.x), split = static_cast<int32_t>(blockIdx.y);

  // The 16 keys of the warp, counted from the start of a full ring, so that their places do not depend on the counts.
  const int lead = p.with_ring ? p.ring_entries : 0, place = 16 * (split * kWide + warp);
  const int32_t* const list = p.lists + static_cast<int64_t>(tok) * p.stride + p.ring_entries - lead + place;
  const bool inside = place < p.stride - p.ring_entries + lead;
  const int4 none = make_int4(-1, -1, -1, -1);
  const int4 counts = __ldg(p.counts + tok);
  const int4 near = inside ? __ldg(reinterpret_cast<const int4*>(list) + 2 * upper) : none;
  const int4 far = inside ? __ldg(reinterpret_cast<const int4*>(list) + 2 * upper + 1) : none;
  int32_t own[2] = {inside ? __ldg(list + g) : -1, inside ? __ldg(list + g + 8) : -1};  // the keys g and g + 8
  if (warp < kWarps) {
    RawQueries raw;
    load_queries(p, raw, tok, warp, lane);
    convert_queries(p, sm, raw, warp, lane);
  }

  const int from = lead - (p.with_ring ? counts.x : 0) - place, to = lead + counts.z - place;
  const int paired = lead + counts.y - place;  // keys before it come in twos
  const auto there = [&](int key, int32_t row) { return key >= from && key < to && row >= 0; };
  const uint32_t rows_at = onecat::sm80::smem_u32(sm.rows[16 * warp]);
  float2 scale[2];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    if (!there(g + 8 * m, own[m])) own[m] = -1;
    scale[m] = own[m] >= 0 ? __ldg(p.rows.scales + own[m]) : make_float2(0.0f, 0.0f);
  }
  const int32_t picks[8] = {near.x, near.y, near.z, near.w, far.x, far.y, far.z, far.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int key = 8 * upper + i;
    const int64_t row = there(key, picks[i]) ? picks[i] : 0;
    copy_16<0>(rows_at + key * 4 * kRowWords + 16 * c16, p.rows.latent + row * 16 + c16);
  }
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    copy_16<kLatent / 2>(rows_at + (g + 8 * m) * 4 * kRowWords + 16 * t,
                         p.rows.rotary + static_cast<int64_t>(max(own[m], 0)) * 4 + t);
  }
  wait_for_copies();
  __syncthreads();

  // Scores. Results of the MMAs: [G][2 * m + e] has the key g + 8m of this warp and the head 2t + e.
  int32_t high[kGroups][4], low[kGroups][4], rotary[kGroups][4];
#pragma unroll
  for (int i = 0; i < 4 * kGroups; ++i) {
    high[i >> 2][i & 3] = 0;
    low[i >> 2][i & 3] = rotary[i >> 2][i & 3] = kMagicBits;
  }
  const uint32_t keys_at = onecat::sm80::smem_u32(sm.rows[16 * warp + c16]) + 16 * upper;
  const auto score_piece = [&]<int kPiece>() {
    uint32_t a[4];
    load_a<32 * kPiece>(a, keys_at);
#pragma unroll
    for (int G = 0; G < kGroups; ++G) {
      if constexpr (kPiece < kLatentPieces) {
        const int at = query_place(kPiece, lane);
        mma_high(high[G], a, sm.query(2 * kPiece, G)[at]);
        mma_low(low[G], a, sm.query(2 * kPiece + 1, G)[at]);
      } else {
        mma_rotary(rotary[G], a, sm.query(kLatentPieces + kPiece, G)[lane]);
      }
    }
  };
  const auto all_pieces = [&]<int... kPiece>(std::integer_sequence<int, kPiece...>) {
    (score_piece.template operator()<kPiece>(), ...);
  };
  all_pieces(std::make_integer_sequence<int, kPieces>{});
  float score[2 * kGroups][2], other[4 * kGroups], top[2 * kGroups], lift[2];
  bool twin[2];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    lift[m] = fminf(scale[m].x * p.unit, kMostUnits) * kLift;
    twin[m] = g + 8 * m < paired;
  }
  // Head i of a lane is 8 * (i / 2) + 2t + i % 2.
  const auto head_of = [&](int i) { return 8 * (i >> 1) + 2 * t + (i & 1); };
#pragma unroll
  for (int i = 0; i < 2 * kGroups; ++i) {
    const float4 head = sm.head[head_of(i)];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int r = 2 * m + (i & 1);
      const float latent = __int_as_float(16 * high[i >> 1][r] + low[i >> 1][r]) - head.x;
      const float turned = __int_as_float(rotary[i >> 1][r]) - head.w;
      const float all = latent + turned * (head.y * scale[m].y);
      score[i][m] = scale[m].x > 0.0f ? all * (head.z * scale[m].x) : kNoScore;
    }
  }
  // A pair has the sum of its two scores, in both places.
#pragma unroll
  for (int i = 0; i < 4 * kGroups; ++i) other[i] = __shfl_xor_sync(0xFFFFFFFFu, score[i >> 1][i & 1], 4);
#pragma unroll
  for (int i = 0; i < 2 * kGroups; ++i) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      if (twin[m]) score[i][m] += other[2 * i + m];
    }
    top[i] = fmaxf(score[i][0], score[i][1]);
  }
  over_lanes<4, 32>(top, [](float a, float b) { return fmaxf(a, b); });
  if (g == 0) {
#pragma unroll
    for (int i = 0; i < 2 * kGroups; ++i) sm.top[head_of(i)][warp] = top[i];
  }
  __syncthreads();
  if (tid < kHeads) {
    float of_warp[kWide], most = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWide; ++w) of_warp[w] = sm.top[tid][w];
#pragma unroll
    for (int w = 0; w < kWide; ++w) most = fmaxf(most, of_warp[w]);
    sm.ref[tid] = most;
  }
  __syncthreads();

  // Weights as FP16, and their sums: of the weights, and of the weights times the scales of their rows.
  float ref[2 * kGroups], sums[4 * kGroups];
#pragma unroll
  for (int i = 0; i < 2 * kGroups; ++i) ref[i] = sm.ref[head_of(i)];
#pragma unroll
  for (int i = 0; i < 2 * kGroups; ++i) {
    uint2* const of_head = &sm.weight[warp][i >> 1][4 * (2 * t + (i & 1)) + (g >> 1)];
    sums[2 * i] = sums[2 * i + 1] = 0.0f;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const float weight = fast_exp2(score[i][m] - ref[i]), lifted = weight * lift[m];
      reinterpret_cast<uint16_t*>(of_head)[2 * m + (g & 1)] =
          static_cast<uint16_t>((__float_as_uint(lifted) + 0x1000u) >> 13);
      sums[2 * i + 1] += lifted;
      if (!(twin[m] && (g & 1) != 0)) sums[2 * i] += weight;
    }
  }
  over_lanes<4, 32>(sums, [](float a, float b) { return a + b; });
  if (g == 0) {
#pragma unroll
    for (int i = 0; i < 2 * kGroups; ++i) sm.sums[head_of(i)][warp] = make_float2(sums[2 * i], sums[2 * i + 1]);
  }
  __syncthreads();
  if (warp >= kWarps) {
    __syncthreads();
    return;
  }

  // Sums of the values. o[i][G]: values 8c + i and 8c + 4 + i of the heads 2t and 2t + 1, with word c = 8 * warp + g.
  float o[4][kGroups][4] = {};
  uint32_t v[4], v_next[4];
  uint2 b[kGroups], b_next[kGroups];
  const auto fetch = [&](int tile, uint32_t(&into)[4], uint2(&w)[kGroups]) {
#pragma unroll
    for (int m = 0; m < 4; ++m) into[m] = sm.rows[16 * tile + 2 * t + 8 * (m >> 1) + (m & 1)][8 * warp + g];
#pragma unroll
    for (int G = 0; G < kGroups; ++G) w[G] = sm.weight[tile][G][lane];
  };
  fetch(0, v, b);
#pragma unroll
  for (int tile = 0; tile < kWide; ++tile) {
    if (tile + 1 < kWide) fetch(tile + 1, v_next, b_next);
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
  float totals[2 * kOwn];
#pragma unroll
  for (int r = 0; r < kOwn; ++r) {
    const float2 f = lane < kWide ? sm.sums[kOwn * warp + r][lane] : make_float2(0.0f, 0.0f);
    totals[2 * r] = f.x, totals[2 * r + 1] = f.y;
  }
  over_lanes<1, (kWide > 8 ? 16 : 8)>(totals, [](float a, float b) { return a + b; });
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < kOwn; ++r) sm.total[kOwn * warp + r] = make_float2(totals[2 * r], totals[2 * r + 1]);
  }
  __syncthreads();

  // The weights had the size kLift / kDown and the values 2^-24 or 2^-20, less 7.5 units each.
  float factor[2 * kGroups], zero[2 * kGroups], all[2 * kGroups];
#pragma unroll
  for (int i = 0; i < 2 * kGroups; ++i) {
    const float2 total = sm.total[head_of(i)];
    all[i] = total.x;
    factor[i] = total.x > 0.0f ? about_1_over(p.unit * total.x) : 0.0f;
    zero[i] = (7.5f / kLift) * total.y * factor[i];
  }
#pragma unroll
  for (int i = 0; i < 2 * kGroups; ++i) {
    if (head_of(i) >= p.heads) continue;
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[j] = o[j][i >> 1][i & 1] * (factor[i] * (16777216.0f * kDown / kLift)) - zero[i];
      x[4 + j] = o[j][i >> 1][2 + (i & 1)] * (factor[i] * (1048576.0f * kDown / kLift)) - zero[i];
    }
    write_out<true>(p, tok, split, head_of(i), 8 * warp + g, x);
    if (p.splits > 1 && tid < 4) write_lse(p, tok, split, head_of(i), ref[i], all[i]);
  }
}

}  // namespace onecat::mla_sparse
