// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Attention: sparse MLA in the latent space over 4-bit context rows on SM70, up to 32 heads.
//
// The queries come multiplied by the key half of kv_b and the transform of the rows, so all heads share one key row.
// The latent values are the attention values too (the caller applies the value half of kv_b).
//
// A CTA serves one query token, or one split of its list, with all heads, in steps of 128 rows:
//   scores:  a warp takes 16 keys. 4-bit values of the rows are FP16 denormals (u * 2^-24 from the low half of a byte,
//            u * 2^-20 from the high one), which the tensor cores take exactly, and so are the bytes of the rotary part.
//            Meanwhile the rows of the next step come from L2 into registers, spread over the scores.
//   weights: 2^(score - ref) with a reference per head that stays unless a score passes it by kMargin. Then, and where
//            rows come in pairs, the step takes a slow path through the largest score of the block.
//   sums:    a warp takes 64 latent values. Then it stores its rows of the next step.
// mma.m8n8k4 is four independent 8 x 8 x 4 products, one per quad = lane / 4 % 4. In its product a lane has row
// (operand A) or column (operand B) r = lane % 4 + 4 * (lane / 16) with all 4 inner values, and of the result the rows
// (lane & 1) + 2 * (e >> 1 & 1) + 4 * (lane / 16) and the columns (lane & 2) + (e & 1) + 4 * (e >> 2), e = 0..7.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include "mla_sparse_common.cuh"

namespace onecat::mla_sparse {

constexpr int kSms = 80;
constexpr int kCarveout = 100;
constexpr int kHeads = 32;
constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kKeySets = 2;    // of 8 keys per warp
constexpr int kRowWords = 84;  // a row in shared memory: 64 latent words, 16 rotary ones, a gap against bank conflicts
constexpr int kQueryPieces = (kLatent + kRotary) / 8;
constexpr float kProduct = 2.384185791015625e-07f;  // 2^-22: size of a query value times a row value in the tensor core

struct alignas(16) Smem {
  uint4 query[kQueryPieces][32];  // operands A for 8 values of the head 8 * quad + r
  uint32_t rows[kStep][kRowWords];
  uint2 weight[kStep / 4][32];  // operand A: four keys of the head 8 * quad + r
  float2 scale[kStep];
  int32_t row[2][kStep];
  float2 head[kHeads];  // what the offsets of the row values add to a score: latent part, rotary part
  float2 part[kHeads][kWarps];
  int32_t mark;  // 1 + the last step with a score far above its reference
};
static_assert(sizeof(Smem) <= 96 * 1024);

__device__ __forceinline__ void mma(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  mma_m8n8k4_rc(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], a0, a1, b0, b1);
}

__device__ __forceinline__ uint32_t times(uint32_t w, float f) {
  const half2 h = __hmul2(*reinterpret_cast<const half2*>(&w), __float2half2_rn(f));
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <bool kSplits>
__global__ __launch_bounds__(kThreads, 1) void mla_sparse_int4_kernel(AttentionParams p) {
  extern __shared__ uint4 smem[];
  Smem& sm = *reinterpret_cast<Smem*>(smem);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) >> 2), own = 8 * quad + r;
  const int first_head = 8 * quad + (lane & 1) + 4 * (lane >> 4);  // its results are of this head and the second next
  const int32_t tok = static_cast<int32_t>(blockIdx.x), split = static_cast<int32_t>(blockIdx.y);
  const Share share = share_of(p, tok, split);
  const int first = share.first, last = share.last;

  const auto row_of = [&](int step) {
    const int j = step * kStep + 16 * warp + lane;
    return lane < 16 && step < last && j < share.total ? __ldg(share.list + j) : -1;
  };
  // An instruction of a warp loads two rows of latent values or eight rotary ones.
  uint4 latent[8], rotary[2];
  float2 scale_next = make_float2(0.0f, 0.0f);
  const auto fetch_latent = [&](int step, int i) {
    const int64_t row = sm.row[step & 1][16 * warp + 2 * i + (lane >> 4)];
    latent[i] = __ldg(p.rows.latent + row * 16 + (lane & 15));
  };
  const auto fetch_rotary = [&](int step, int i) {
    const int64_t row = sm.row[step & 1][16 * warp + 8 * i + (lane >> 2)];
    rotary[i] = __ldg(p.rows.rotary + row * 4 + (lane & 3));
  };
  const auto store_rows = [&]() {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      *reinterpret_cast<uint4*>(&sm.rows[16 * warp + 2 * i + (lane >> 4)][4 * (lane & 15)]) = latent[i];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      *reinterpret_cast<uint4*>(&sm.rows[16 * warp + 8 * i + (lane >> 2)][64 + 4 * (lane & 3)]) = rotary[i];
    }
    if (lane < 16) sm.scale[16 * warp + lane] = scale_next;
  };

  int32_t row_after = row_of(first + 1);
  constexpr int kOwn = kQueryPieces / kWarps;
  uint4 x[kOwn];
#pragma unroll
  for (int i = 0; i < kOwn; ++i) {
    x[i] = own < p.heads ? __ldg(p.q + (static_cast<int64_t>(tok) * p.heads + own) * kQueryPieces + kOwn * warp + i)
                         : make_uint4(0u, 0u, 0u, 0u);
  }
  {
    const int32_t row = row_of(first);
    if (lane < 16) {
      sm.row[first & 1][16 * warp + lane] = max(row, 0);
      sm.row[(first + 1) & 1][16 * warp + lane] = max(row_after, 0);
      if (row >= 0) scale_next = __ldg(p.rows.scales + row);
    }
  }
  if (tid == 0) sm.mark = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) fetch_latent(first, i);
  fetch_rotary(first, 0);
  fetch_rotary(first, 1);

  // Queries in the order of the operands: of eight latent values, 0..3 meet the low halves of the row's bytes and 4..7
  // the high ones, which are 16 times larger, each in the order 0 2 1 3. All products then have the size kProduct.
  float sum = 0.0f, sum_r = 0.0f;
#pragma unroll
  for (int i = 0; i < kOwn; ++i) {
    const int piece = kOwn * warp + i;
    const bool is_latent = piece < kLatent / 8;
    const float high = is_latent ? 0.25f : 4.0f;
    const uint4 v = x[i];
    sm.query[piece][lane] =
        make_uint4(times(__byte_perm(v.x, v.y, 0x5410u), 4.0f), times(__byte_perm(v.x, v.y, 0x7632u), 4.0f),
                   times(__byte_perm(v.z, v.w, 0x5410u), high), times(__byte_perm(v.z, v.w, 0x7632u), high));
    const float s = ((half_at(v.x, 0) + half_at(v.x, 1)) + (half_at(v.y, 0) + half_at(v.y, 1))) +
                    ((half_at(v.z, 0) + half_at(v.z, 1)) + (half_at(v.w, 0) + half_at(v.w, 1)));
    if (is_latent) sum += s;
    else sum_r += s;
  }
  sm.part[own][warp] = make_float2(sum * (7.5f * kProduct), sum_r * (128.0f * kProduct));
  __syncthreads();
  {
    const int head = 4 * warp + (lane >> 3);
    float2 f = sm.part[head][lane & 7];
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      f.x += __shfl_xor_sync(0xFFFFFFFFu, f.x, d);
      f.y += __shfl_xor_sync(0xFFFFFFFFu, f.y, d);
    }
    if ((lane & 7) == 0) sm.head[head] = f;
  }
  store_rows();
  __syncthreads();

  // o[i]: values 8c + i of the heads and columns c - 8 * warp of an MMA result.
  float o[8][8] = {}, ref[2] = {-INFINITY, -INFINITY};
  // Sums over the keys that this lane weighed: of the weights, and of the weights times the scales of their rows.
  float p_sum[2] = {}, w_sum[2] = {};
  const float2 offset[2] = {sm.head[first_head], sm.head[first_head + 2]};
  const float to_log2 = p.score_scale / kProduct;
  for (int step = first; step < last; ++step) {
    if (lane < 16) scale_next = row_after >= 0 ? __ldg(p.rows.scales + row_after) : make_float2(0.0f, 0.0f);
    const int32_t row_far = row_of(step + 2);

    // Entry e of a result has the head first_head + 2 * (e >> 1 & 1) and the key col + (e & 1) + 4 * (e >> 2) of a set.
    float score[kKeySets][8] = {}, weight[kKeySets][8], lift[kKeySets][4], to_score[kKeySets][4];
    const uint4* key[kKeySets];
    uint4 now[kKeySets], next[kKeySets];
    const int col = 16 * warp + (lane & 2);
#pragma unroll
    for (int k = 0; k < kKeySets; ++k) {
      key[k] = reinterpret_cast<const uint4*>(sm.rows[16 * warp + 8 * k + r]);
      now[k] = key[k][kLatent / 32];
    }
#pragma unroll
    for (int j = 0; j < kRotary / 16; ++j) {
      if (j & 1) fetch_rotary(step + 1, j >> 1);
      const uint4 q0 = sm.query[kLatent / 8 + 2 * j][lane], q1 = sm.query[kLatent / 8 + 2 * j + 1][lane];
#pragma unroll
      for (int k = 0; k < kKeySets; ++k) {
        next[k] = key[k][j + 1 < kRotary / 16 ? kLatent / 32 + 1 + j : 0];
        const uint4 w = now[k];
        mma(score[k], q0.x, q0.y, w.x & 0x00FF00FFu, (w.x >> 8) & 0x00FF00FFu);
        mma(score[k], q0.z, q0.w, w.y & 0x00FF00FFu, (w.y >> 8) & 0x00FF00FFu);
        mma(score[k], q1.x, q1.y, w.z & 0x00FF00FFu, (w.z >> 8) & 0x00FF00FFu);
        mma(score[k], q1.z, q1.w, w.w & 0x00FF00FFu, (w.w >> 8) & 0x00FF00FFu);
      }
#pragma unroll
      for (int k = 0; k < kKeySets; ++k) now[k] = next[k];
    }
    // The rotary part in units of the latent one, so that the latent products add to it.
#pragma unroll
    for (int k = 0; k < kKeySets; ++k) {
      float ratio[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 s = sm.scale[col + 8 * k + (i & 1) + 4 * (i >> 1)];
        lift[k][i] = fminf(s.x * p.unit, kMostUnits) * kLift;
        to_score[k][i] = s.x * to_log2;
        ratio[i] = s.y;
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = (e & 1) + 2 * (e >> 2), h = (e >> 1) & 1;
        score[k][e] = (score[k][e] - offset[h].y) * ratio[i] - offset[h].x;
      }
    }
#pragma unroll
    for (int j = 0; j < kLatent / 32; ++j) {
      if (j & 1) fetch_latent(step + 1, j >> 1);
      const uint4 q0 = sm.query[4 * j][lane], q1 = sm.query[4 * j + 1][lane];
      const uint4 q2 = sm.query[4 * j + 2][lane], q3 = sm.query[4 * j + 3][lane];
#pragma unroll
      for (int k = 0; k < kKeySets; ++k) {
        if (j + 1 < kLatent / 32) next[k] = key[k][j + 1];
        const uint4 w = now[k];
        mma(score[k], q0.x, q0.y, w.x & 0x000F000Fu, (w.x >> 8) & 0x000F000Fu);
        mma(score[k], q0.z, q0.w, w.x & 0x00F000F0u, (w.x >> 8) & 0x00F000F0u);
        mma(score[k], q1.x, q1.y, w.y & 0x000F000Fu, (w.y >> 8) & 0x000F000Fu);
        mma(score[k], q1.z, q1.w, w.y & 0x00F000F0u, (w.y >> 8) & 0x00F000F0u);
        mma(score[k], q2.x, q2.y, w.z & 0x000F000Fu, (w.z >> 8) & 0x000F000Fu);
        mma(score[k], q2.z, q2.w, w.z & 0x00F000F0u, (w.z >> 8) & 0x00F000F0u);
        mma(score[k], q3.x, q3.y, w.w & 0x000F000Fu, (w.w >> 8) & 0x000F000Fu);
        mma(score[k], q3.z, q3.w, w.w & 0x00F000F0u, (w.w >> 8) & 0x00F000F0u);
        now[k] = next[k];
      }
    }
    float most = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8 * kKeySets; ++i) {
      const int k = i >> 3, e = i & 7;
      const float to = to_score[k][(e & 1) + 2 * (e >> 2)];
      score[k][e] = to > 0.0f ? score[k][e] * to : kNoScore;
    }
    const auto weigh = [&]() {
#pragma unroll
      for (int i = 0; i < 4 * kKeySets; ++i) {  // two keys of one head
        const int k = i >> 2, c4 = (i >> 1) & 1, h = i & 1, e = 4 * c4 + 2 * h;
        uint32_t bits[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const float d = score[k][e + b] - ref[h];
          most = fmaxf(most, d);
          weight[k][e + b] = fast_exp2(d);
          bits[b] = __float_as_uint(weight[k][e + b] * lift[k][2 * c4 + b]) + 0x1000u;
        }
        uint2* const to = &sm.weight[4 * warp + 2 * k + c4][(lane & 29) + 2 * h];
        reinterpret_cast<uint32_t*>(to)[(lane >> 1) & 1] = (bits[0] >> 13) | ((bits[1] << 3) & 0xFFFF0000u);
      }
    };
    weigh();
    if (most > kMargin) sm.mark = step + 1;
    if (lane < 16) sm.row[step & 1][16 * warp + lane] = max(row_far, 0);
    row_after = row_far;
    __syncthreads();
    const auto twin = [&](int k, int e) { return step * kStep + col + 8 * k + 4 * (e >> 2) < share.paired; };
    if (sm.mark == step + 1 || step * kStep < share.paired) {
      // A pair has the sum of its two scores, in both places.
#pragma unroll
      for (int i = 0; i < 4 * kKeySets; ++i) {
        const int k = i >> 2, e = 2 * (i & 3);
        if (twin(k, e)) score[k][e] = score[k][e + 1] = score[k][e] + score[k][e + 1];
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float top = -INFINITY;
#pragma unroll
        for (int i = 0; i < 4 * kKeySets; ++i) {
          top = fmaxf(top, score[i >> 2][4 * ((i >> 1) & 1) + 2 * h + (i & 1)]);
        }
        top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
        if ((lane & 2) == 0) sm.part[first_head + 2 * h][warp].y = top;
      }
      __syncthreads();
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float top = -INFINITY;
        for (int w = 0; w < kWarps; ++w) top = fmaxf(top, sm.part[first_head + 2 * h][w].y);
        if (top > ref[h] + kMargin) {
          const float keep = fast_exp2(ref[h] - top);
          ref[h] = top;
          p_sum[h] *= keep;
          w_sum[h] *= keep;
#pragma unroll
          for (int i = 0; i < 32; ++i) o[i >> 2][4 * ((i >> 1) & 1) + 2 * h + (i & 1)] *= keep;
        }
      }
      __syncthreads();
      weigh();
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8 * kKeySets; ++i) {
      const int k = i >> 3, e = i & 7, h = (e >> 1) & 1;
      w_sum[h] += weight[k][e] * lift[k][(e & 1) + 2 * (e >> 2)];
      if (!((e & 1) != 0 && twin(k, e))) p_sum[h] += weight[k][e];
    }

    // The lane's column r of operand B: word 8 * warp + r of four keys.
    const uint32_t* const at = &sm.rows[0][8 * warp + r];
    uint2 a = sm.weight[0][lane], a_next = a;
    uint32_t v[4], v_next[4] = {};
#pragma unroll
    for (int m = 0; m < 4; ++m) v[m] = at[m * kRowWords];
#pragma unroll 4
    for (int j = 0; j < kStep / 4; ++j) {
      if (j + 1 < kStep / 4) {
        a_next = sm.weight[j + 1][lane];
#pragma unroll
        for (int m = 0; m < 4; ++m) v_next[m] = at[(4 * j + 4 + m) * kRowWords];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t pick = 0x4400u + 0x1111u * i;
        const uint32_t y0 = __byte_perm(v[0], v[1], pick), y1 = __byte_perm(v[2], v[3], pick);
        mma(o[i], a.x, a.y, y0 & 0x000F000Fu, y1 & 0x000F000Fu);
        mma(o[4 + i], a.x, a.y, y0 & 0x00F000F0u, y1 & 0x00F000F0u);
      }
      a = a_next;
#pragma unroll
      for (int m = 0; m < 4; ++m) v[m] = v_next[m];
    }
    __syncthreads();
    store_rows();  // only what this warp reads in the next step, so there is no need to wait
    asm volatile("" ::: "memory");
  }

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    p_sum[h] += __shfl_xor_sync(0xFFFFFFFFu, p_sum[h], 2);
    w_sum[h] += __shfl_xor_sync(0xFFFFFFFFu, w_sum[h], 2);
    if ((lane & 2) == 0) sm.part[first_head + 2 * h][warp] = make_float2(p_sum[h], w_sum[h]);
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int head = first_head + 2 * h;
    if (head >= p.heads) continue;
    float all = 0.0f, scaled = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float2 f = sm.part[head][w];
      all += f.x;
      scaled += f.y;
    }
    // The weights had the size kLift / kDown and the values 2^-24 or 2^-20, less 7.5 units each.
    const float f = all > 0.0f ? 1.0f / (p.unit * all) : 0.0f, zero = (7.5f / kLift) * scaled * f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int e = 4 * (b >> 1) + 2 * h + (b & 1);
      float y[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = o[i][e] * (f * ((i < 4 ? 16777216.0f : 1048576.0f) * kDown / kLift)) - zero;
      write_out<kSplits>(p, tok, split, head, 8 * warp + (lane & 2) + (b & 1) + 4 * (b >> 1), y);
    }
    if (kSplits && warp == 0 && (lane & 2) == 0) write_lse(p, tok, split, head, ref[h], all);
  }
}

}  // namespace onecat::mla_sparse
