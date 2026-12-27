// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: 8-head DSA indexer scorer for SM80 (Mode A, flat queries).
//
//   score[t][s] = sum_h w[t][h] * relu(q[t][h] . k[s])   for every owned key s of token t's sequence
//
// A CTA serves up to 16 query tokens of one sequence and walks over tiles of 128 keys:
//   - the queries stay in registers, as MMA operands, for the whole walk;
//   - a key tile is decoded from INT8 to FP16 once, into shared memory, and read by every warp;
//   - the heads are summed by a reduce-scatter that leaves one finished score per lane.
// Split between the 4 warps: up to 4 tokens (decode) all warps hold the same tokens and take a quarter of
// the keys; up to 8 tokens two token groups x two key halves; above that one group of 4 tokens per warp.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "mla_indexer_common.cuh"

namespace {

using onecat::sm80::ldmatrix_x4;
using onecat::sm80::mma_m16n8k16_f16_f32;
using onecat::sm80::smem_u32;

constexpr int kHeads = onecat::sm80::kIndexH8Heads;
constexpr int kDim = 128;
constexpr int kKeys = 128;      // per tile
constexpr int kStepKeys = 16;   // per MMA step: two n8 halves
constexpr int kSteps = kKeys / kStepKeys;
constexpr int kKSteps = kDim / 16;
constexpr int kThreads = 128;
constexpr int kCtaTokens = 16;
constexpr int kCtasPerSm = 4;
constexpr int kSms = 126;
constexpr int32_t kNever = INT_MAX - kStepKeys;  // position of a key that no token sees

struct H8Params {
  const uint4* q;        // [rows][8][128] FP16
  const float* w;        // [rows][8]
  const uint4* k;        // [phys rows][128] INT8
  const float* k_scale;  // [phys rows][2], one per 64 dims
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  const int32_t* owned_lb;
  const int32_t* owned_counts;
  __half* scores;
  int32_t rows, cta_rows, page_shift, max_blocks, max_owned, ratio_shift, dcp_shift, stride;
};

// Slot of 8 FP16 values in a tile of 128 rows x 128 columns. Eight neighboring rows use different banks,
// so an ldmatrix never waits for itself.
__device__ __forceinline__ int tile_slot(int row, int col8) {
  return (row << 4) | (col8 ^ (row & 7));
}

// Group of 4 tokens that a warp serves.
__device__ __forceinline__ int token_group(int groups, int warp) {
  return (groups == 1) ? 0 : ((groups == 2) ? (warp & 1) : warp);
}

// c: products of two tokens (A: registers 0,1; B: 2,3) x 8 heads with 16 keys. Returns this lane's score:
// token A or B by lane bit 2, key 8 * bit 3 + 2 * (lane & 3) + bit 4.
__device__ __forceinline__ float sum_heads(const float (&c)[2][4], float w_keep, float w_send, int lane) {
  const bool b2 = (lane & 4) != 0, b3 = (lane & 8) != 0, b4 = (lane & 16) != 0;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a = c[i >> 1][i & 1], b = c[i >> 1][(i & 1) + 2];
    const float send = fmaxf(b2 ? a : b, 0.0f) * w_send;
    v[i] = fmaf(fmaxf(b2 ? b : a, 0.0f), w_keep, __shfl_xor_sync(0xFFFFFFFFu, send, 4));
  }
  float u[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    u[i] = (b3 ? v[2 + i] : v[i]) + __shfl_xor_sync(0xFFFFFFFFu, b3 ? v[i] : v[2 + i], 8);
  }
  return (b4 ? u[1] : u[0]) + __shfl_xor_sync(0xFFFFFFFFu, b4 ? u[0] : u[1], 16);
}

__global__ __launch_bounds__(kThreads, kCtasPerSm) void mla_index_score_h8_kernel(H8Params p) {
  __shared__ alignas(16) uint4 tile[kKeys * kDim / 8];
  __shared__ float s_w[kCtaTokens][kHeads];
  __shared__ int32_t s_vis[kCtaTokens];  // number of keys the token may see
  __shared__ int32_t s_first[kSteps];    // position of the first key of each group of 16
  __shared__ int32_t s_run[2];           // first token and token count of the run; not kept in registers

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const bool b2 = (lane & 4) != 0, b3 = (lane & 8) != 0, b4 = (lane & 16) != 0;
  const int head = lane >> 2;
  const int lane_key = (b3 ? 8 : 0) + 2 * (lane & 3) + (b4 ? 1 : 0);
  const int32_t first_col = static_cast<int32_t>(blockIdx.x) * kKeys;
  const int32_t col_step = static_cast<int32_t>(gridDim.x) * kKeys;
  const int32_t page_mask = (1 << p.page_shift) - 1;
  const __half neg_inf = idx_neg_inf_half();

  const int32_t row_beg = static_cast<int32_t>(blockIdx.y) * p.cta_rows;
  const int32_t row_end = min(p.rows, row_beg + p.cta_rows);
  for (int32_t t0 = row_beg, t_next = 0; t0 < row_end; t0 = t_next) {
    // One run of tokens of the same sequence.
    const int32_t seq = __ldg(p.token_to_seq + t0);
    t_next = t0 + 1;
    while (t_next < row_end && __ldg(p.token_to_seq + t_next) == seq) ++t_next;
    const int32_t nt = t_next - t0;
    const int32_t total = (seq >= 0) ? min(__ldg(p.owned_counts + seq) << p.page_shift, p.stride) : 0;
    if (first_col >= total) continue;

    const int groups = (nt + 3) >> 2;
    const int grp = token_group(groups, warp);

    // Stage the queries in the tile (row = token * 8 + head), then load this warp's 4 tokens.
    if (t0 != row_beg) __syncthreads();
    const uint4* q = p.q + static_cast<int64_t>(t0) * (kHeads * kDim / 8);
    for (int u = 0; u < groups * 4; u += 4) {
      uint4 v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] = (u + j < nt) ? __ldg(q + (u + j) * kThreads + tid) : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) tile[tile_slot((u + j) * kHeads + (tid >> 4), tid & 15)] = v[j];
    }
    const int t = tid >> 3;
    s_w[t][tid & 7] = (t < nt) ? __ldg(p.w + static_cast<int64_t>(t0) * kHeads + tid) : 0.0f;
    if (tid < kCtaTokens) {
      const int32_t pos = (tid < nt) ? __ldg(p.positions + t0 + tid) : -1;
      s_vis[tid] = (pos >= 0) ? (pos + 1) >> p.ratio_shift : 0;
    }
    if (tid == 0) {
      s_run[0] = t0;
      s_run[1] = nt;
    }
    __syncthreads();
    uint32_t qa[2][kKSteps][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int k = 0; k < kKSteps; ++k) {
        const int row = (grp * 4 + m * 2 + (b3 ? 1 : 0)) * kHeads + (lane & 7);
        ldmatrix_x4(qa[m][k][0], qa[m][k][1], qa[m][k][2], qa[m][k][3],
                    smem_u32(&tile[tile_slot(row, k * 2 + (b4 ? 1 : 0))]));
      }
    }

    for (int32_t col0 = first_col; col0 < total; col0 += col_step) {
      // Three waves of loads: logical block, physical block, then 128 bytes of keys per thread.
      int32_t row16[kSteps];
      int32_t first = kNever;
#pragma unroll
      for (int g = 0; g < kSteps; ++g) {
        const int32_t col = col0 + g * kStepKeys;
        row16[g] = (col < total) ? __ldg(p.owned_lb + static_cast<int64_t>(seq) * p.max_owned +
                                         (col >> p.page_shift))
                                 : -1;
      }
#pragma unroll
      for (int g = 0; g < kSteps; ++g) {
        const int32_t lb = row16[g];
        if (tid == g && lb >= 0) first = (lb << p.page_shift) + ((col0 + g * kStepKeys) & page_mask);
        // The owned list holds this rank's real blocks only, so the physical block needs no more checks.
        row16[g] = (lb >= 0) ? __ldg(p.block_table + static_cast<int64_t>(seq) * p.max_blocks + lb) >> p.dcp_shift
                             : -1;
      }
      uint4 raw[kSteps];
      float scale[kSteps];
      bool in_range = true;
#pragma unroll
      for (int g = 0; g < kSteps; ++g) {
        raw[g] = make_uint4(0u, 0u, 0u, 0u);
        scale[g] = 1.0f;
        if (row16[g] >= 0) {
          const int64_t row = (static_cast<int64_t>(row16[g]) << p.page_shift) +
                              ((col0 + g * kStepKeys) & page_mask) + (tid >> 3);
          raw[g] = __ldcs(p.k + row * (kDim / 16) + (tid & 7));
          scale[g] = __ldg(p.k_scale + row * 2 + ((tid & 7) >> 2));
        }
      }
      __syncthreads();  // nobody reads the previous tile any more
      if (tid < kSteps) s_first[tid] = first;
#pragma unroll
      for (int g = 0; g < kSteps; ++g) in_range = in_range && idx_scale_fits_fp16(scale[g]);
      const int row = tid >> 3, c = (tid & 7) * 2, flip = (tid >> 2) & 1;
      auto store = [&](int g, const uint4& lo, const uint4& hi) {
        tile[tile_slot(g * kStepKeys + row, c + flip)] = flip ? hi : lo;
        tile[tile_slot(g * kStepKeys + row, c + (flip ^ 1))] = flip ? lo : hi;
      };
      if (in_range) {
#pragma unroll
        for (int g = 0; g < kSteps; ++g) {
          store(g, idx_dequant_i8x8_in_range(make_uint2(raw[g].x, raw[g].y), scale[g]),
                idx_dequant_i8x8_in_range(make_uint2(raw[g].z, raw[g].w), scale[g]));
        }
      } else {
#pragma unroll
        for (int g = 0; g < kSteps; ++g) {
          store(g, idx_dequant_i8x8_to_h2x4(make_uint2(raw[g].x, raw[g].y), scale[g]),
                idx_dequant_i8x8_to_h2x4(make_uint2(raw[g].z, raw[g].w), scale[g]));
        }
      }
      __syncthreads();

      // The lane finishes token `keep` of each pair and hands its share of the other token to lane ^ 4.
      const int32_t run_t0 = s_run[0], run_nt = s_run[1];
      const int run_groups = (run_nt + 3) >> 2;
      const int t_grp = token_group(run_groups, warp) * 4;
      const int step_lo = (run_groups == 1) ? warp * 2 : ((run_groups == 2) ? (warp >> 1) * 4 : 0);
      const int step_hi = step_lo + ((t_grp >= run_nt) ? 0 : ((run_groups == 1) ? 2 : ((run_groups == 2) ? 4 : 8)));
      const bool two_pairs = t_grp + 2 < run_nt;
      const int32_t vis_max = max(max(s_vis[t_grp], s_vis[t_grp + 1]), max(s_vis[t_grp + 2], s_vis[t_grp + 3]));
      for (int s = step_lo; s < step_hi; ++s) {
        const int32_t pos0 = s_first[s];
        float acc[2][2][4] = {};
        if (pos0 < vis_max) {
          const int key = s * kStepKeys + (b4 ? 8 : 0) + (lane & 7);
#pragma unroll
          for (int k = 0; k < kKSteps; ++k) {
            uint32_t kb[4];
            ldmatrix_x4(kb[0], kb[1], kb[2], kb[3], smem_u32(&tile[tile_slot(key, k * 2 + (b3 ? 1 : 0))]));
#pragma unroll
            for (int m = 0; m < 2; ++m) {
              if (m == 1 && !two_pairs) continue;
#pragma unroll
              for (int n = 0; n < 2; ++n) {
                float(&d)[4] = acc[m][n];
                mma_m16n8k16_f16_f32(d[0], d[1], d[2], d[3], qa[m][k][0], qa[m][k][1], qa[m][k][2],
                                     qa[m][k][3], kb[2 * n], kb[2 * n + 1], d[0], d[1], d[2], d[3]);
              }
            }
          }
        }
        const int32_t col = col0 + s * kStepKeys + lane_key;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          if (m == 1 && !two_pairs) continue;
          const int keep = t_grp + m * 2 + (b2 ? 1 : 0);
          const float score = sum_heads(acc[m], s_w[keep][head], s_w[keep ^ 1][head], lane);
          if (keep < run_nt && col < p.stride) {
            p.scores[static_cast<int64_t>(run_t0 + keep) * p.stride + col] =
                (pos0 + lane_key < s_vis[keep]) ? __float2half_rn(score) : neg_inf;
          }
        }
      }
    }
  }
}

template <typename T>
constexpr T ceil_div(T a, T b) {
  return (a + b - 1) / b;
}

}  // namespace

void onecat::sm80::launch_index_score_h8(const OnecatMlaIndexInt8Desc& d, cudaStream_t stream) {
  H8Params p;
  p.q = static_cast<const uint4*>(d.q_idx_fp16);
  p.w = d.q_weights_fp32;
  p.k = static_cast<const uint4*>(d.k_idx_cache_i8);
  p.k_scale = d.k_idx_scales_fp32;
  p.block_table = d.block_table;
  p.token_to_seq = d.token_to_seq;
  p.positions = d.positions;
  p.owned_lb = d.out_owned_lb;
  p.owned_counts = d.out_owned_counts;
  p.scores = static_cast<__half*>(d.out_scores_fp16);
  p.rows = d.num_rows;
  // Rows of different sequences share no keys, so a decode step gives each sequence its own CTAs.
  p.cta_rows = (d.num_rows <= 64 && d.num_seqs > 1)
                   ? std::min(kCtaTokens, ceil_div(d.num_rows, d.num_seqs))
                   : kCtaTokens;
  p.page_shift = idx_dcp_pow2_shift(d.page_size_comp);
  p.max_blocks = d.max_blocks_per_seq;
  p.max_owned = d.max_owned_blocks;
  p.ratio_shift = idx_dcp_pow2_shift(d.ratio);
  p.dcp_shift = idx_dcp_pow2_shift(std::max(d.dcp_size, 1));
  p.stride = d.score_stride;

  // One wave of CTAs fills every SM and walks over all tiles. A few CTAs more would run as a second wave
  // and double the time.
  const int32_t gy = ceil_div(p.rows, p.cta_rows);
  const int64_t tiles = ceil_div(p.stride, kKeys);
  const int64_t wave = std::max(kCtasPerSm * kSms - gy, 1);
  const int64_t walk = ceil_div(tiles * gy, wave);
  const dim3 grid(static_cast<unsigned int>(ceil_div(tiles, walk)), static_cast<unsigned int>(gy));
  mla_index_score_h8_kernel<<<grid, kThreads, 0, stream>>>(p);
}
