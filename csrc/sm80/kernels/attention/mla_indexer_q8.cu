// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: 32-head DSA indexer scorer with INT8 queries for SM80 (Mode A, one rank).
//
//   score[t][s] = scale[s] * sum_h w[t][h] * relu(q[t][h] . k[s])
//
// Keys and queries are INT8 with one scale per row; the scale of a query is part of its weight. A warp keeps a tile of
// 64 keys in registers and takes one token after the other, 8 heads at a time.
//   - The 128 columns may come in any order as long as both operands share it. So a lane holds 32 bytes in a row of its
//     key or head: columns 32 * (lane & 3) and up.
//   - The integer sums start at the bits of 2.0. Read as FP32, a sum is then 2 + dot / 2^22, or a value below 2 for a
//     negative dot. One subtraction that clamps to [0, 1] gives relu(dot) / 2^22, exactly, because |dot| < 2^21.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "mla_indexer_common.cuh"

namespace {

constexpr int kHeads = onecat::sm80::kIndexQ8Heads;
constexpr int kKeyBlocks = 4, kKeys = 16 * kKeyBlocks;
constexpr int kWarps = 4, kBlocksPerSm = 4;
constexpr int32_t kNever = INT_MAX - 256;  // position of a key that no token sees
constexpr int32_t kTwoBits = 0x40000000;   // of 2.0
constexpr float kDotUnits = 0x1p22f;

struct Q8Params {
  const uint4* q;         // [rows][32][128] INT8
  const float2* w;        // [rows][32]
  const uint4* k;         // [phys rows][128] INT8
  const float2* k_scale;  // [phys rows], the same for both halves
  const int32_t *block_table, *token_to_seq, *positions, *owned_lb, *owned_counts;
  __half* scores;
  int32_t rows, group_rows, page_shift, max_blocks, max_owned, stride;
  uint32_t zero;
};

// 16 keys x 8 heads x 32 columns.
__device__ __forceinline__ void mma_s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float relu_part(int32_t sum) { return __saturatef(__int_as_float(sum) - 2.0f); }

// 32 columns of one head: 4 steps of two registers.
struct Head {
  uint32_t v[8];
};

__device__ __forceinline__ Head load_head(const uint4* q, int group) {
  const uint4 lo = __ldg(q + group * 64), hi = __ldg(q + group * 64 + 1);
  return {{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};
}

// Block (x, y): key tile x for token group y. Its warps hold the same keys and share the tokens.
// Rows of the products: lane L has keys 2 * (L >> 2) and + 1 of each 16, which lets it write two scores at once.
__global__ __launch_bounds__(32 * kWarps, kBlocksPerSm) void mla_index_score_q8_kernel(Q8Params p) {
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31, row = lane >> 2, part = lane & 3;
  const int32_t group_beg = static_cast<int32_t>(blockIdx.y) * p.group_rows;
  const int32_t warp_rows = (min(p.rows - group_beg, p.group_rows) + kWarps - 1) / kWarps;
  const int32_t row_end = min(p.rows, min(group_beg + p.group_rows, group_beg + (warp + 1) * warp_rows));

  uint32_t key[kKeyBlocks][4][4];
  // What a token needs only once is not kept in registers.
  __shared__ float s_scale[kWarps][2][32];       // of the two keys that a lane finishes
  __shared__ int32_t s_pos[kWarps][kKeyBlocks];  // position of the first of 16 keys
  __shared__ int32_t s_loaded[kWarps];           // sequence of the keys
  s_loaded[warp] = -1;
  __syncwarp();
  for (int32_t t = group_beg + warp * warp_rows; t < row_end; ++t) {
    const int32_t seq = __ldg(p.token_to_seq + t);
    if (seq != s_loaded[warp]) {
      __syncwarp();
      s_loaded[warp] = seq;
      const int32_t total = seq >= 0 ? min(__ldg(p.owned_counts + seq) << p.page_shift, p.stride) : 0;
      const int32_t page_mask = (1 << p.page_shift) - 1;
#pragma unroll
      for (int b = 0; b < kKeyBlocks; ++b) {
        const int32_t col = static_cast<int32_t>(blockIdx.x) * kKeys + 16 * b;
        const int32_t lb = col < total ? __ldg(p.owned_lb + static_cast<int64_t>(seq) * p.max_owned + (col >> p.page_shift)) : -1;
        // The owned list holds real blocks only, so the physical block needs no more checks.
        const int64_t at = lb >= 0 ? (static_cast<int64_t>(__ldg(p.block_table + static_cast<int64_t>(seq) * p.max_blocks + lb))
                                      << p.page_shift) + (col & page_mask) + 2 * row : 0;
        if (lane == b) s_pos[warp][b] = lb >= 0 ? (lb << p.page_shift) + (col & page_mask) : kNever;
        if (part == b) {
          s_scale[warp][0][lane] = __ldg(p.k_scale + at).x;
          s_scale[warp][1][lane] = __ldg(p.k_scale + at + 1).x;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 v = __ldg(p.k + (at + (i & 1)) * 8 + part * 2 + (i >> 1));
          const int step = i & 2, r = i & 1;
          // An operand takes four registers in a row from two keys. With `^ zero`, which the compiler cannot see
          // through, they are put together once here and not before every product.
          key[b][step][r] = v.x ^ p.zero;
          key[b][step][r + 2] = v.y ^ p.zero;
          key[b][step + 1][r] = v.z ^ p.zero;
          key[b][step + 1][r + 2] = v.w ^ p.zero;
        }
      }
      __syncwarp();
    }
    if (s_pos[warp][0] == kNever) continue;  // no keys of this sequence here
    const int32_t last = __ldg(p.positions + t);
    float sum[2 * kKeyBlocks] = {};
    if (s_pos[warp][0] <= last) {
      const uint4* q = p.q + (static_cast<int64_t>(t) * kHeads + row) * 8 + part * 2;
#pragma unroll
      for (int group = 0; group < kHeads / 8; ++group) {
        const Head head = load_head(q, group);
        const float2 w = __ldg(p.w + static_cast<int64_t>(t) * (kHeads / 2) + group * 4 + part);
        // Two blocks of keys at a time: the other warps of the unit fill the latency of the chain.
#pragma unroll
        for (int pair = 0; pair < kKeyBlocks; pair += 2) {
          int32_t dot[2][4];
#pragma unroll
          for (int i = 0; i < 8; ++i) dot[i >> 2][i & 3] = kTwoBits;
#pragma unroll
          for (int i = 0; i < 8; ++i) mma_s8(dot[i & 1], key[pair + (i & 1)][i >> 1], head.v[i & 6], head.v[(i & 6) + 1]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int32_t(&d)[4] = dot[i >> 1];
            float& s = sum[2 * pair + i];
            s = fmaf(w.y, relu_part(d[2 * (i & 1) + 1]), fmaf(w.x, relu_part(d[2 * (i & 1)]), s));
          }
        }
      }
      // The four lanes of a row hold two heads of each group. Add them up; lane `part` finishes keys of block `part`.
#pragma unroll
      for (int n = kKeyBlocks, bit = 2; bit > 0; n >>= 1, bit >>= 1) {
#pragma unroll
        for (int i = 0; i < n; ++i) {
          sum[i] = ((part & bit) ? sum[n + i] : sum[i]) + __shfl_xor_sync(0xFFFFFFFFu, (part & bit) ? sum[i] : sum[n + i], bit);
        }
      }
    }
    __syncwarp();  // the compiler would read the scales before the products and keep them in registers
    const int32_t pos = s_pos[warp][part] + 2 * row, col = static_cast<int32_t>(blockIdx.x) * kKeys + 16 * part + 2 * row;
    const __half lo = pos <= last ? __float2half_rn(sum[0] * kDotUnits * s_scale[warp][0][lane]) : idx_neg_inf_half();
    const __half hi = pos + 1 <= last ? __float2half_rn(sum[1] * kDotUnits * s_scale[warp][1][lane]) : idx_neg_inf_half();
    *reinterpret_cast<__half2*>(p.scores + static_cast<int64_t>(t) * p.stride + col) = __halves2half2(lo, hi);
  }
}

template <typename T>
constexpr T ceil_div(T a, T b) {
  return (a + b - 1) / b;
}

}  // namespace

void onecat::sm80::launch_index_score_q8(const OnecatMlaIndexInt8Desc& d, cudaStream_t stream) {
  Q8Params p;
  p.q = static_cast<const uint4*>(d.q_idx_fp16);
  p.w = reinterpret_cast<const float2*>(d.q_weights_fp32);
  p.k = static_cast<const uint4*>(d.k_idx_cache_i8);
  p.k_scale = reinterpret_cast<const float2*>(d.k_idx_scales_fp32);
  p.block_table = d.block_table;
  p.token_to_seq = d.token_to_seq;
  p.positions = d.positions;
  p.owned_lb = d.out_owned_lb;
  p.owned_counts = d.out_owned_counts;
  p.scores = static_cast<__half*>(d.out_scores_fp16);
  p.rows = d.num_rows;
  // Rows of different sequences share no keys, so a decode step gives each sequence its own blocks.
  p.group_rows = (d.num_rows <= 64 && d.num_seqs > 1) ? ceil_div(d.num_rows, d.num_seqs) : 64;
  p.page_shift = idx_dcp_pow2_shift(d.page_size_comp);
  p.max_blocks = d.max_blocks_per_seq;
  p.max_owned = d.max_owned_blocks;
  p.stride = d.score_stride;
  p.zero = 0u;
  const dim3 grid(static_cast<unsigned int>(ceil_div(p.stride, kKeys)), static_cast<unsigned int>(ceil_div(p.rows, p.group_rows)));
  mla_index_score_q8_kernel<<<grid, 32 * kWarps, 0, stream>>>(p);
}
