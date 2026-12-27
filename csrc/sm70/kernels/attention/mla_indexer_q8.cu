// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: 32-head DSA indexer scorer with INT8 queries for SM70 (Mode A, one rank).
//
//   score[t][s] = scale[s] * sum_h w[t][h] * relu(q[t][h] . k[s])
//
// Keys and queries are INT8 with one scale per row; the scale of a query is part of its weight. FP16 holds the INT8
// values and FP32 the sums of their products without rounding.
// A CTA serves a tile of 256 keys: every warp keeps 64 of them as INT8 in registers. For one token after the other the
// queries go to shared memory as FP16, and all warps read the 32 heads, 8 at a time. Two byte moves turn four keys
// into FP16 values that are 1152 too large. The sums start at -1152 times the sum of the query, which takes that off.
//
// The m8n8k4 product of a warp is four products of 8 keys x 8 heads x 4 columns. Lane L with q = (L >> 2) & 3,
// h = L >> 4 and l = L & 3 brings one key and head 4h + l. Its sum e belongs to row 8q + 4h + (L & 1) + 2 * ((e >> 1) & 1)
// and head (L & 2) + (e & 1) + 4 * (e >> 2). The keys are placed so that the two rows of a lane are neighbors.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "mla_indexer_q8.cuh"

#include "../common/sm70_common.cuh"

#include <algorithm>

namespace {

constexpr int kHeads = onecat::sm70::kIndexQ8Heads;
constexpr int kSteps = 32;                 // of 4 columns
constexpr int kWarps = 4, kWarpKeys = 64, kKeys = kWarps * kWarpKeys;
constexpr int kCtasPerSm = 4, kSms = 80;
constexpr int kMaxGroupRows = 64;
constexpr int32_t kNever = INT_MAX - 256;  // position of a key that no token sees

struct Q8Params {
  const uint4* q;         // [rows][32][128] INT8
  const float* w;         // [rows][32]
  const uint4* k;         // [phys rows][128] INT8
  const float2* k_scale;  // [phys rows], the same for both halves
  const int32_t *block_table, *token_to_seq, *positions, *owned_lb, *owned_counts;
  __half* scores;
  int32_t rows, group_rows, page_shift, max_blocks, max_owned, stride;
};

constexpr uint32_t kExp1024 = 0x64006400u;
constexpr float kOffset = 1152.0f;

// Four INT8 values v, given as v + 128, as exact FP16 values v + kOffset: the bytes become mantissas of 1024.
__device__ __forceinline__ uint2 plus_offset(uint32_t w, uint32_t exp1024) {
  uint2 r;
  asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(r.x) : "r"(w), "r"(exp1024));
  asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(r.y) : "r"(w), "r"(exp1024));
  return r;
}

__device__ __forceinline__ uint2 as_fp16(uint32_t w) {
  const uint2 r = plus_offset(w ^ 0x80808080u, kExp1024);
  const half2 off = __float2half2_rn(-kOffset);
  const half2 lo = __hadd2(*reinterpret_cast<const half2*>(&r.x), off), hi = __hadd2(*reinterpret_cast<const half2*>(&r.y), off);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

// Sum of four INT8 values.
__device__ __forceinline__ int byte_sum(uint32_t w) { return __dp4a(static_cast<int>(w), 0x01010101, 0); }

__device__ __forceinline__ void mma(float (&c)[8], uint2 a, uint2 b) {
  ONECAT_SM70_MMA_M8N8K4_F32(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], a.x, a.y, b.x, b.y);
}

// Head of sum e among 8.
__device__ __forceinline__ int head_of(int lane, int e) { return (lane & 2) + (e & 1) + 4 * (e >> 2); }

__device__ __forceinline__ __half neg_inf() { return __ushort_as_half(0xFC00u); }

__global__ __launch_bounds__(32 * kWarps, kCtasPerSm) void mla_index_score_q8_kernel(Q8Params p) {
  // Four columns of a head per slot. Eight heads next to each other use different banks: step s of head h is in slot s ^ (h & 7).
  __shared__ alignas(16) uint2 s_q[kHeads][kSteps];
  __shared__ float s_w[kHeads];
  __shared__ float s_scale[kKeys];
  __shared__ int32_t s_pos[kKeys / 16];  // position of the first of 16 keys
  __shared__ float s_start[kHeads];      // of the sums
  // kExp1024, read again for each group of heads. With a constant the compiler would convert all keys once before the
  // loops and run out of registers.
  __shared__ uint32_t s_exp1024[kHeads / 8];

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int quad = 8 * ((lane >> 2) & 3) + 4 * (lane >> 4), brings = 4 * (lane >> 4) + (lane & 3);
  const int32_t row_beg = static_cast<int32_t>(blockIdx.y) * p.group_rows, row_end = min(p.rows, row_beg + p.group_rows);
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * kKeys;

  uint32_t key[2][kSteps];
  int32_t loaded = -1;
  bool any = false;
  for (int32_t t = row_beg; t < row_end; ++t) {
    const int32_t seq = __ldg(p.token_to_seq + t);
    if (seq != loaded) {
      __syncthreads();
      loaded = seq;
      const int32_t total = seq >= 0 ? min(__ldg(p.owned_counts + seq) << p.page_shift, p.stride) : 0;
      any = col0 < total;
      if (any) {
        const int32_t page_mask = (1 << p.page_shift) - 1;
        // Physical row of a key of the tile, or -1.
        const auto row_of = [&](int at, int32_t& pos) -> int64_t {
          const int32_t col = col0 + at;
          const int32_t lb = col < total ? __ldg(p.owned_lb + static_cast<int64_t>(seq) * p.max_owned + (col >> p.page_shift)) : -1;
          pos = lb >= 0 ? (lb << p.page_shift) + (col & page_mask) : kNever;
          // The owned list holds real blocks only, so the physical block needs no more checks.
          return lb >= 0 ? (static_cast<int64_t>(__ldg(p.block_table + static_cast<int64_t>(seq) * p.max_blocks + lb)) << p.page_shift) +
                               (col & page_mask) : -1;
        };
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          const int at = warp * kWarpKeys + 32 * m + quad + 2 * (lane & 1) + ((lane >> 1) & 1);
          int32_t pos;
          const int64_t row = row_of(at, pos);
          s_scale[at] = row >= 0 ? __ldg(p.k_scale + row).x : 0.0f;
          if ((at & 15) == 0) s_pos[at >> 4] = pos;
#pragma unroll
          for (int i = 0; i < kSteps / 4; ++i) {
            const uint4 v = row >= 0 ? __ldg(p.k + row * 8 + i) : make_uint4(0u, 0u, 0u, 0u);
            key[m][4 * i] = v.x ^ 0x80808080u;
            key[m][4 * i + 1] = v.y ^ 0x80808080u;
            key[m][4 * i + 2] = v.z ^ 0x80808080u;
            key[m][4 * i + 3] = v.w ^ 0x80808080u;
          }
        }
      }
    }
    if (!any) continue;  // no keys of this sequence here
    __syncthreads();     // nobody reads the queries of the previous token any more
    const int32_t last = __ldg(p.positions + t);
    float sum[4] = {};   // two keys of each block of 32
    if (s_pos[0] <= last) {
      const uint4* q = p.q + static_cast<int64_t>(t) * (kHeads * 8);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int u = tid + 128 * i, head = u >> 3, step = 4 * (u & 7), flip = head & 7;
        const uint4 v = __ldg(q + u);
        s_q[head][step ^ flip] = as_fp16(v.x);
        s_q[head][(step + 1) ^ flip] = as_fp16(v.y);
        s_q[head][(step + 2) ^ flip] = as_fp16(v.z);
        s_q[head][(step + 3) ^ flip] = as_fp16(v.w);
        int total = byte_sum(v.x) + byte_sum(v.y) + byte_sum(v.z) + byte_sum(v.w);
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) total += __shfl_xor_sync(0xFFFFFFFFu, total, d);
        if ((u & 7) == 0) s_start[head] = -kOffset * static_cast<float>(total);
      }
      if (tid < kHeads / 8) s_exp1024[tid] = kExp1024;
      if (tid < kHeads) s_w[tid] = __ldg(p.w + static_cast<int64_t>(t) * kHeads + tid);
      __syncthreads();
      for (int first = 0; first < kHeads; first += 8) {
        float dot[2][8];  // [block of keys]
#pragma unroll
        for (int e = 0; e < 8; ++e) dot[0][e] = dot[1][e] = s_start[first + head_of(lane, e)];
        const uint32_t exp1024 = s_exp1024[first / 8];
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
          const uint2 heads = s_q[first + brings][s ^ brings];
#pragma unroll
          for (int m = 0; m < 2; ++m) mma(dot[m], plus_offset(key[m][s], exp1024), heads);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float w = s_w[first + head_of(lane, e)];
#pragma unroll
          for (int m = 0; m < 2; ++m) {
            float& to = sum[2 * m + ((e >> 1) & 1)];
            to = fmaf(w, fmaxf(dot[m][e], 0.0f), to);
          }
        }
      }
      // Lanes L and L ^ 2 hold half of the heads each: one finishes the first block of keys, the other the second.
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const float send = (lane & 2) ? sum[n] : sum[2 + n];
        sum[n] = ((lane & 2) ? sum[2 + n] : sum[n]) + __shfl_xor_sync(0xFFFFFFFFu, send, 2);
      }
    }
    const int at = warp * kWarpKeys + 16 * (lane & 2) + quad + 2 * (lane & 1);
    const int32_t pos = s_pos[at >> 4] + (at & 15);
    const __half lo = pos <= last ? __float2half_rn(sum[0] * s_scale[at]) : neg_inf();
    const __half hi = pos + 1 <= last ? __float2half_rn(sum[1] * s_scale[at + 1]) : neg_inf();
    if (col0 + at < p.stride) {
      *reinterpret_cast<half2*>(p.scores + static_cast<int64_t>(t) * p.stride + col0 + at) = __halves2half2(lo, hi);
    }
  }
}

template <typename T>
constexpr T ceil_div(T a, T b) {
  return (a + b - 1) / b;
}

// Rows per CTA with the shortest longest path: the busiest unit works on the most rows, and a CTA costs about one more
// for its keys. With several sequences only parts that keep them apart.
int32_t best_group_rows(int32_t rows, int32_t seqs, int64_t tiles) {
  const int32_t run = seqs > 1 ? ceil_div(rows, seqs) : rows;
  int32_t best = std::min(run, kMaxGroupRows);
  int64_t best_cost = INT64_MAX;
  for (int32_t g = std::min(run, kMaxGroupRows); g >= 1; --g) {
    if (seqs > 1 && run % g != 0) continue;
    const int64_t cost = ceil_div<int64_t>(tiles * ceil_div(rows, g), kSms) * (g + 1);
    if (cost < best_cost) {
      best = g;
      best_cost = cost;
    }
  }
  return best;
}

}  // namespace

void onecat::sm70::launch_index_score_q8(const OnecatMlaIndexInt8Desc& d, cudaStream_t stream) {
  Q8Params p;
  p.q = static_cast<const uint4*>(d.q_idx_fp16);
  p.w = d.q_weights_fp32;
  p.k = static_cast<const uint4*>(d.k_idx_cache_i8);
  p.k_scale = reinterpret_cast<const float2*>(d.k_idx_scales_fp32);
  p.block_table = d.block_table;
  p.token_to_seq = d.token_to_seq;
  p.positions = d.positions;
  p.owned_lb = d.out_owned_lb;
  p.owned_counts = d.out_owned_counts;
  p.scores = static_cast<__half*>(d.out_scores_fp16);
  p.rows = d.num_rows;
  p.page_shift = __builtin_ctz(static_cast<unsigned int>(d.page_size_comp));
  p.max_blocks = d.max_blocks_per_seq;
  p.max_owned = d.max_owned_blocks;
  p.stride = d.score_stride;
  const int32_t tiles = ceil_div(p.stride, kKeys);
  p.group_rows = best_group_rows(p.rows, d.num_seqs, tiles);
  const dim3 grid(static_cast<unsigned int>(tiles), static_cast<unsigned int>(ceil_div(p.rows, p.group_rows)));
  mla_index_score_q8_kernel<<<grid, 32 * kWarps, 0, stream>>>(p);
}
