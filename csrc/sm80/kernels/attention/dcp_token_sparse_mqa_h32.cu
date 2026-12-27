// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: token-sparse MQA for 32 query heads on SM80 (D=256, INT8 KV, one KV head).
//
// A CTA serves one query token, or one split of its key list, with all 32 heads, so every selected key and
// value is read and decoded once:
//   1. the rows that this rank owns are packed, in list order, into a table in shared memory;
//   2. per step of 128 keys: scores = K x Q^T (a warp takes 16 keys, all dims), softmax (a warp takes 4 heads),
//      O += P x V (a warp takes 32 dims, all heads). Two barriers per step.
// Keys and values go from the cache straight into MMA operand registers. The dims of a dot product and the
// columns of O may come in any order, so a lane takes neighboring bytes of a row, and the queries are staged
// in the order that matches.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "dcp_token_sparse_mqa_h32.cuh"

namespace {

using onecat::dcp_detail::dcp_filter_block;
using onecat::dcp_detail::dcp_pow2_shift;
using onecat::dcp_detail::kDcpLn2;
using onecat::dcp_detail::kDcpLog2E;
using onecat::dcp_detail::TokenSparseOut;
using onecat::sm80::ldmatrix_x4;
using onecat::sm80::mma_m16n8k16_f16_f32;
using onecat::sm80::smem_u32;

constexpr int kHeads = 32;
constexpr int kDim = 256;
constexpr int kStep = 128;  // keys per softmax step
constexpr int kTile = 16;   // keys per MMA
constexpr int kTiles = kStep / kTile;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kCtasPerSm = 2;
constexpr int kSms = 126;
constexpr int kSmemPerSm = 164 * 1024;
constexpr int kMaxRows = 2048;  // list entries per CTA
constexpr int kListWaves = kMaxRows / kThreads;
constexpr int kMaxTopK = 1 << 20;  // keeps top_k * splits within 32 bits
constexpr int kSplitRows = 64;    // owned keys per split that a small launch aims for
constexpr int kWeightBits = 14;   // the weights of the values stay below 2^14
constexpr int32_t kMinUnit = -100;

struct H32Params {
  const uint4* q;        // [groups][tokens][heads][256] FP16
  const uint4* k;        // [phys rows][256] INT8
  const uint32_t* v;     // [phys rows][256] INT8
  const float* k_scale;  // [phys rows]
  const float* v_scale;  // [phys rows]
  const int32_t* block_table;
  const int32_t* list;  // null: every position up to the query
  const int32_t* token_to_seq;
  const int32_t* seq_lens;
  const int32_t* positions;
  TokenSparseOut dst;
  int32_t num_seqs, num_tokens, max_q_len, top_k, list_stride, max_blocks, group_shift, page_shift;
  int32_t dcp_mask, dcp_shift, dcp_rank, virtual_dummy, phys_dummy;
  float score_scale;  // to log2 units
};

struct alignas(16) H32Smem {
  uint4 query[kHeads][32];         // [8 * head group + 16-byte piece][lane], in MMA operand order
  float score[kHeads][kStep + 4];  // log2 units; the 4 extra columns move neighboring heads to other banks
  uint4 weight[kHeads * kStep / 8];  // FP16 softmax weight x value scale, see weight_slot
  int32_t row[kMaxRows];             // physical rows of the owned keys
  float v_scale[kStep];
  float4 state[kHeads];  // {factor for the old O, log2 of the largest weight, sum of weights, unit of O}
  int32_t count[kWarps];
};

// Slot of 8 weights. Eight neighboring heads use different banks, so an ldmatrix never waits for itself.
__device__ __forceinline__ int weight_slot(int head, int col8) {
  return head * (kStep / 8) + (col8 ^ (head & 7));
}

__device__ __forceinline__ float pow2(int32_t n) {
  return __uint_as_float(static_cast<uint32_t>(n + 127) << 23);
}

// Smallest n with x < 2^n, for x >= 0.
__device__ __forceinline__ int32_t exponent_above(float x) {
  return static_cast<int32_t>((__float_as_uint(x) >> 23) & 0xFFu) - 126;
}

__device__ __forceinline__ float max_of_8_lanes(float x) {
#pragma unroll
  for (int d = 1; d < 8; d <<= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, d));
  return x;
}

__device__ __forceinline__ float sum_of_8_lanes(float x) {
#pragma unroll
  for (int d = 1; d < 8; d <<= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, d);
  return x;
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
  const half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Row of query `head` of this token: the heads of the rank groups follow each other.
__device__ __forceinline__ int64_t head_row(int head, int32_t tok, int64_t tokens_per_group, int32_t group_shift) {
  return (((head >> group_shift) * tokens_per_group + tok) << group_shift) + (head & ((1 << group_shift) - 1));
}

__global__ __launch_bounds__(kThreads, kCtasPerSm) void dcp_token_sparse_mqa_h32_kernel(H32Params p) {
  extern __shared__ uint4 smem[];
  H32Smem& sm = *reinterpret_cast<H32Smem*>(smem);

  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;  // row or column group and place in the group of an MMA operand
  const int32_t tok = static_cast<int32_t>(blockIdx.x), split = static_cast<int32_t>(blockIdx.y);

  // Three waves of loads: queries, list and sequence; physical blocks; then the rows themselves.
  uint4 query[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    query[i] = __ldg(p.q + head_row(g + 8 * i, tok, p.num_tokens, p.group_shift) * (kDim / 8) +
                     (q + 4 * (warp >> 1)) * 2 + (warp & 1));
  }
  const int32_t seq = (p.token_to_seq != nullptr) ? __ldg(p.token_to_seq + tok)
                                                  : ((p.max_q_len > 0) ? tok / p.max_q_len : tok);
  const int32_t last = (p.positions != nullptr) ? __ldg(p.positions + tok) : INT_MAX - 1;
  int32_t limit = 0;
  int32_t cand[kListWaves];
  if (p.list != nullptr) {
    const int32_t* list = p.list + static_cast<int64_t>(tok) * p.list_stride;
    const int32_t beg = p.top_k * split / p.dst.splits, end = p.top_k * (split + 1) / p.dst.splits;
#pragma unroll
    for (int i = 0; i < kListWaves; ++i) {
      const int32_t j = beg + i * kThreads + tid;
      cand[i] = (j < end) ? __ldg(list + j) : -1;
    }
    if (seq >= 0 && seq < p.num_seqs) limit = min(__ldg(p.seq_lens + seq), last + 1);
  } else {
    if (seq >= 0 && seq < p.num_seqs) limit = min(__ldg(p.seq_lens + seq), last + 1);
    const int32_t span = max(min(p.top_k, limit), 0);
    const int32_t beg = span * split / p.dst.splits, end = span * (split + 1) / p.dst.splits;
#pragma unroll
    for (int i = 0; i < kListWaves; ++i) {
      const int32_t j = beg + i * kThreads + tid;
      cand[i] = (j < end) ? j : -1;
    }
  }
  // From here on: physical row, or -1 for entries that are empty, not visible or owned by another rank.
  const int32_t* blocks = p.block_table + static_cast<int64_t>(seq) * p.max_blocks;
#pragma unroll
  for (int i = 0; i < kListWaves; ++i) {
    const int32_t pos = cand[i], lb = pos >> p.page_shift;
    int32_t pb = -1;
    if (pos >= 0 && pos < limit && lb < p.max_blocks) {
      pb = dcp_filter_block(__ldg(blocks + lb), p.dcp_mask, p.dcp_shift, p.dcp_rank, p.virtual_dummy, p.phys_dummy);
    }
    cand[i] = (pb >= 0) ? (pb << p.page_shift) + (pos & ((1 << p.page_shift) - 1)) : -1;
  }

  // Pack the rows by warp, wave and lane. The order depends on the list only, so results repeat bit by bit.
  int32_t slot[kListWaves], mine = 0;
#pragma unroll
  for (int i = 0; i < kListWaves; ++i) {
    const uint32_t has = __ballot_sync(0xFFFFFFFFu, cand[i] >= 0);
    slot[i] = mine + __popc(has & ((1u << lane) - 1u));
    mine += __popc(has);
  }
  if (lane == 0) sm.count[warp] = mine;
#pragma unroll
  for (int i = 0; i < 4; ++i) sm.query[warp + 8 * i][lane] = query[i];
  __syncthreads();
  int32_t first = 0, n = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    const int32_t c = sm.count[w];
    if (w < warp) first += c;
    n += c;
  }
#pragma unroll
  for (int i = 0; i < kListWaves; ++i) {
    if (cand[i] >= 0) sm.row[first + slot[i]] = cand[i];
  }
  __syncthreads();

  // This lane's part of O: heads g + 8 * (2 * a + (c >> 1)), dims 32 * warp + 4 * (2 * q + (c & 1)) + d.
  float o[2][4][4] = {};
  float top = -INFINITY, total = 0.0f;  // state of the head that this lane helps with in the softmax
  int32_t unit = kMinUnit;              // O is kept in units of 2^(unit - kWeightBits)

  for (int32_t base = 0; base < n; base += kStep) {
    const int32_t keys = min(n - base, kStep);

    // Scores of 16 keys per warp. MMA rows g and g + 8 are the neighboring keys `key` and `key + 1`.
    {
      const int key = warp * kTile + 2 * g;
      const bool has0 = key < keys, has1 = key + 1 < keys;
      float acc[4][4] = {};
      float f0 = 0.0f, f1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
      if (warp * kTile < keys) {
        const int2 r = *reinterpret_cast<const int2*>(&sm.row[base + key]);
        uint4 k0[4], k1[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          k0[s] = has0 ? __ldg(p.k + static_cast<int64_t>(r.x) * (kDim / 16) + q + 4 * s) : make_uint4(0u, 0u, 0u, 0u);
          k1[s] = has1 ? __ldg(p.k + static_cast<int64_t>(r.y) * (kDim / 16) + q + 4 * s) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (has0) {
          f0 = __ldg(p.k_scale + r.x);
          u0 = __ldg(p.v_scale + r.x);
        }
        if (has1) {
          f1 = __ldg(p.k_scale + r.y);
          u1 = __ldg(p.v_scale + r.y);
        }
        if (tid < 2 * keys) {
          attn_prefetch_l2(p.v + static_cast<int64_t>(sm.row[base + (tid >> 1)]) * (kDim / 4) + (tid & 1) * 32);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          uint4 b[4];
#pragma unroll
          for (int h = 0; h < 4; ++h) b[h] = sm.query[8 * h + s][lane];
          const uint2 w0 = (s & 1) ? make_uint2(k0[s >> 1].z, k0[s >> 1].w) : make_uint2(k0[s >> 1].x, k0[s >> 1].y);
          const uint2 w1 = (s & 1) ? make_uint2(k1[s >> 1].z, k1[s >> 1].w) : make_uint2(k1[s >> 1].x, k1[s >> 1].y);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const uint32_t x0 = e ? w0.y : w0.x, x1 = e ? w1.y : w1.x;
            const uint32_t a0 = int8x2_to_half2_exact(x0, 0x4140u), a2 = int8x2_to_half2_exact(x0, 0x4342u);
            const uint32_t a1 = int8x2_to_half2_exact(x1, 0x4140u), a3 = int8x2_to_half2_exact(x1, 0x4342u);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              float(&d)[4] = acc[h];
              mma_m16n8k16_f16_f32(d[0], d[1], d[2], d[3], a0, a1, a2, a3, e ? b[h].z : b[h].x, e ? b[h].w : b[h].y,
                                   d[0], d[1], d[2], d[3]);
            }
          }
        }
      }
      f0 *= p.score_scale;
      f1 *= p.score_scale;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          *reinterpret_cast<float2*>(&sm.score[8 * h + 2 * q + c][key]) =
              make_float2(has0 ? acc[h][c] * f0 : -INFINITY, has1 ? acc[h][2 + c] * f1 : -INFINITY);
        }
      }
      if (q == 0) *reinterpret_cast<float2*>(&sm.v_scale[key]) = make_float2(u0, u1);
    }

    // The values this lane needs: 4 dims of 32 keys. They arrive while the softmax runs.
    uint32_t v[kTiles][4];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int key = t * kTile + 8 * i + 2 * q;
        const int2 r = *reinterpret_cast<const int2*>(&sm.row[base + key]);
        const uint32_t* col = p.v + warp * 8 + g;
        v[t][2 * i] = (key < keys) ? __ldg(col + static_cast<int64_t>(r.x) * (kDim / 4)) : 0u;
        v[t][2 * i + 1] = (key + 1 < keys) ? __ldg(col + static_cast<int64_t>(r.y) * (kDim / 4)) : 0u;
      }
    }
    __syncthreads();

    // Softmax: 8 lanes per head, 16 keys each. The weights carry the scale of their value row, in a common unit
    // that keeps them in the normal range of FP16.
    {
      const int head = warp * 4 + (lane >> 3), part = lane & 7;
      float s[kTile], u[kTile];
#pragma unroll
      for (int i = 0; i < kTile; i += 4) {
        const float4 a = *reinterpret_cast<const float4*>(&sm.score[head][part * kTile + i]);
        const float4 b = *reinterpret_cast<const float4*>(&sm.v_scale[part * kTile + i]);
        s[i] = a.x; s[i + 1] = a.y; s[i + 2] = a.z; s[i + 3] = a.w;
        u[i] = b.x; u[i + 1] = b.y; u[i + 2] = b.z; u[i + 3] = b.w;
      }
      float s_max = s[0], u_max = u[0];
#pragma unroll
      for (int i = 1; i < kTile; ++i) {
        s_max = fmaxf(s_max, s[i]);
        u_max = fmaxf(u_max, u[i]);
      }
      const float new_top = fmaxf(top, max_of_8_lanes(s_max));
      const int32_t new_unit = max(unit, exponent_above(max_of_8_lanes(u_max)));
      const float to_weight = pow2(kWeightBits - new_unit);
      float sum = 0.0f;
      uint32_t w[kTile / 2];
#pragma unroll
      for (int i = 0; i < kTile; i += 2) {
        const float p0 = fast_exp2(s[i] - new_top), p1 = fast_exp2(s[i + 1] - new_top);
        sum += p0 + p1;
        w[i / 2] = half2_bits(p0 * (u[i] * to_weight), p1 * (u[i + 1] * to_weight));
      }
      sm.weight[weight_slot(head, 2 * part)] = make_uint4(w[0], w[1], w[2], w[3]);
      sm.weight[weight_slot(head, 2 * part + 1)] = make_uint4(w[4], w[5], w[6], w[7]);
      const float keep = fast_exp2(top - new_top);  // 0 in the first step
      total = total * keep + sum_of_8_lanes(sum);
      if (part == 0) {
        sm.state[head] =
            make_float4(keep * pow2(max(unit - new_unit, -126)), new_top, total, pow2(new_unit - kWeightBits));
      }
      top = new_top;
      unit = new_unit;
    }
    __syncthreads();

    if (tid < 2 * (n - base - kStep)) {
      attn_prefetch_l2(p.k + static_cast<int64_t>(sm.row[base + kStep + (tid >> 1)]) * (kDim / 16) + (tid & 1) * 8);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const float keep = sm.state[g + 8 * h].x;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        o[h >> 1][d][2 * (h & 1)] *= keep;
        o[h >> 1][d][2 * (h & 1) + 1] *= keep;
      }
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      if (t * kTile >= keys) continue;
      uint32_t w[2][4];
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        ldmatrix_x4(w[a][0], w[a][1], w[a][2], w[a][3],
                    smem_u32(&sm.weight[weight_slot(16 * a + (lane & 15), 2 * t + (lane >> 4))]));
      }
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const uint32_t pick = (d < 2) ? 0x5140u : 0x7362u, sel = (d & 1) ? 0x4342u : 0x4140u;
        const uint32_t b0 = int8x2_to_half2_exact(__byte_perm(v[t][0], v[t][1], pick), sel);
        const uint32_t b1 = int8x2_to_half2_exact(__byte_perm(v[t][2], v[t][3], pick), sel);
#pragma unroll
        for (int a = 0; a < 2; ++a) {
          float(&c)[4] = o[a][d];
          mma_m16n8k16_f16_f32(c[0], c[1], c[2], c[3], w[a][0], w[a][1], w[a][2], w[a][3], b0, b1, c[0], c[1], c[2],
                               c[3]);
        }
      }
    }
  }

#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const int head = g + 8 * h, col = 32 * warp + 8 * q;
    const float4 st = (n > 0) ? sm.state[head] : make_float4(0.0f, -INFINITY, 0.0f, 0.0f);
    const float f = (st.z > 0.0f) ? st.w / st.z : 0.0f;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = o[h >> 1][i & 3][2 * (h & 1) + (i >> 2)] * f;
    if (p.dst.splits > 1) {
      const int64_t part = (static_cast<int64_t>(tok) * kHeads + head) * p.dst.splits + split;
      float4* dst = reinterpret_cast<float4*>(p.dst.split_o + part * kDim + col);
      dst[0] = make_float4(x[0], x[1], x[2], x[3]);
      dst[1] = make_float4(x[4], x[5], x[6], x[7]);
    } else {
      const int32_t local = (tok << p.group_shift) + (head & ((1 << p.group_shift) - 1));
      __half* dst = reinterpret_cast<__half*>(p.dst.out + (head >> p.group_shift) * p.dst.out_stride) +
                    static_cast<int64_t>(local) * kDim + col;
      *reinterpret_cast<uint4*>(dst) = make_uint4(half2_bits(x[0], x[1]), half2_bits(x[2], x[3]),
                                                  half2_bits(x[4], x[5]), half2_bits(x[6], x[7]));
    }
  }
  if (warp == 0) {
    const float4 st = (n > 0) ? sm.state[lane] : make_float4(0.0f, -INFINITY, 0.0f, 0.0f);
    const float lse = (st.z > 0.0f) ? (st.y + __log2f(st.z)) * kDcpLn2 : -INFINITY;
    if (p.dst.splits > 1) {
      p.dst.split_lse[(static_cast<int64_t>(tok) * kHeads + lane) * p.dst.splits + split] = lse;
    } else if (p.dst.lse != nullptr) {
      const int32_t local = (tok << p.group_shift) + (lane & ((1 << p.group_shift) - 1));
      reinterpret_cast<float*>(p.dst.lse + (lane >> p.group_shift) * p.dst.lse_stride)[local] = lse;
    }
  }
}

}  // namespace

namespace onecat::dcp_detail {

bool token_sparse_h32_fits(const OnecatDcpTokenSparseMqaDesc& d, int32_t num_q_groups, int64_t out_stride) {
  const uintptr_t bits = reinterpret_cast<uintptr_t>(d.q) | reinterpret_cast<uintptr_t>(d.k_cache) |
                         reinterpret_cast<uintptr_t>(d.v_cache) | reinterpret_cast<uintptr_t>(d.out_local) |
                         static_cast<uintptr_t>(out_stride);
  return d.kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD && d.num_kv_heads == 1 &&
         num_q_groups * d.num_q_heads == kHeads && d.head_dim == kDim && d.k_scales != nullptr &&
         d.v_scales != nullptr && d.top_k <= kMaxTopK && compute_pow2_shift(d.block_size) >= 0 &&
         (bits & 15u) == 0u;
}

int32_t token_sparse_h32_min_splits(const OnecatDcpTokenSparseMqaDesc& d) {
  return std::max(1, ceil_div(d.top_k, kMaxRows));
}

int32_t token_sparse_h32_splits(const OnecatDcpTokenSparseMqaDesc& d) {
  // More splits than this add partial results without making a CTA faster: 64 keys keep half of its warps busy.
  const int32_t useful = ceil_div(d.top_k, d.dcp_size * kSplitRows);
  return std::max(token_sparse_h32_min_splits(d), std::min(useful, kSms / std::max(1, d.num_tokens)));
}

OnecatStatus launch_token_sparse_h32(const OnecatDcpTokenSparseMqaDesc& d, const TokenSparseOut& out, int dev,
                                     cudaStream_t stream) {
  static std::atomic<uint32_t> configured{0u};
  const uint32_t bit = (dev >= 0 && dev < 32) ? 1u << dev : 0u;
  if (bit == 0u || (configured.load(std::memory_order_relaxed) & bit) == 0u) {
    constexpr int kBytes = static_cast<int>(sizeof(H32Smem));
    constexpr int kPercent = (kCtasPerSm * kBytes * 100 + kSmemPerSm - 1) / kSmemPerSm;
    static_assert(kPercent <= 100);
    ONECAT_CUDA_CHECK(cudaFuncSetAttribute(dcp_token_sparse_mqa_h32_kernel,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes));
    ONECAT_CUDA_CHECK(cudaFuncSetAttribute(dcp_token_sparse_mqa_h32_kernel,
                                           cudaFuncAttributePreferredSharedMemoryCarveout, kPercent));
    configured.fetch_or(bit, std::memory_order_relaxed);
  }
  H32Params p;
  p.q = static_cast<const uint4*>(d.q);
  p.k = static_cast<const uint4*>(d.k_cache);
  p.v = static_cast<const uint32_t*>(d.v_cache);
  p.k_scale = d.k_scales;
  p.v_scale = d.v_scales;
  p.block_table = d.block_table;
  p.list = d.topk_tokens;
  p.token_to_seq = d.token_to_seq;
  p.seq_lens = d.seq_lens;
  p.positions = d.query_positions;
  p.dst = out;
  p.num_seqs = d.num_seqs;
  p.num_tokens = d.num_tokens;
  p.max_q_len = d.max_q_len;
  p.top_k = d.top_k;
  p.list_stride = (d.topk_stride > 0) ? d.topk_stride : d.top_k;
  p.max_blocks = d.max_blocks_per_seq;
  p.group_shift = compute_pow2_shift(d.num_q_heads);
  p.page_shift = compute_pow2_shift(d.block_size);
  p.dcp_mask = d.dcp_size - 1;
  p.dcp_shift = dcp_pow2_shift(d.dcp_size);
  p.dcp_rank = d.dcp_rank;
  p.virtual_dummy = (d.virtual_dummy_block > 0) ? d.virtual_dummy_block : -1;
  p.phys_dummy = d.phys_dummy_block;
  p.score_scale = d.softmax_scale * kDcpLog2E;
  const dim3 grid(static_cast<unsigned int>(d.num_tokens), static_cast<unsigned int>(out.splits));
  dcp_token_sparse_mqa_h32_kernel<<<grid, kThreads, sizeof(H32Smem), stream>>>(p);
  return check_kernel_launch("onecat_attn_dcp_token_sparse_mqa(h32)");
}

}  // namespace onecat::dcp_detail
