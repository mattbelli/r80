// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Attention: context rows in 4 bits and what every part of the sparse MLA over them shares.
//
// A row has 512 latent values, key and value of all heads in one, and 64 rotary ones. It lies in three arrays:
//   latent, 256 bytes: the values after an orthonormal Hadamard transform, value = (u - 7.5) * scale with u = 0..15.
//     32-bit word c has the values 8c .. 8c + 7: byte j has value 8c + j in its low half, 8c + 4 + j in its high one.
//   rotary, 64 bytes: value = (u - 128) * scale with u = 1..255.
//   scales: {latent scale, rotary scale / latent scale}. A latent scale of zero marks an empty row.
// A row in 8 bits is a pair of rows: the coarse one with 16 times the scale of the fine one, which has a rotary scale
// of zero. v = (16 * uc + uf - 127.5) * scale is the sum of the two.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include "paged_attn_common.cuh"

namespace onecat::mla_sparse {

constexpr int kLatent = 512;
constexpr int kRotary = 64;
constexpr int kStep = 128;               // entries of a list per softmax step
constexpr int kMaxPicks = 2048;
constexpr int kRingEntries = 256;        // the last 128 rows of a ring, as pairs
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kDown = 1.92592994438723585305597794258e-34f;  // 2^-112: FP32 bits >> 13 are FP16 bits then
constexpr float kLift = 64.0f * kDown;   // size of the FP16 weights
constexpr float kMostUnits = 15.0f;      // and the largest scale in them
constexpr float kMargin = 6.0f;          // log2 by which a score may pass the reference that the weights refer to
constexpr float kNoScore = -1e30f;       // of an empty row

struct RowBank {
  uint4* latent;   // [rows][16]
  uint4* rotary;   // [rows][4]
  float2* scales;  // [rows]
};

// The fine rows that belong to rows of the pages. Every slot has those of its first positions, which stay there, and a
// ring for the later ones.
struct FineRows {
  int32_t base, first, ring;

  __device__ __forceinline__ int32_t row(int32_t slot, int32_t pos) const {
    const int32_t of_slot = base + slot * (first + ring);
    if (pos < first) return of_slot + pos;
    return ring > 0 ? of_slot + first + pos % ring : -1;
  }
};

struct AttentionParams {
  const uint4* q;        // [tokens][heads][72] FP16: 512 latent values, 64 rotary ones
  RowBank rows;
  const int32_t* lists;  // [tokens][stride] row numbers, see mla_sparse_row_list_kernel
  const int4* counts;    // [tokens]
  uint4* out;            // [tokens][heads][64] FP16
  uint4* split_out;      // [tokens][splits][heads][64] FP16
  float* split_lse;      // [tokens][splits][heads] log2 of the sum of the weights
  int32_t heads, stride, ring_entries, with_ring, splits;
  float score_scale;     // to log2 units
  float unit;            // 1 / the usual latent scale
};

// What a block does of a token's list: the steps `first` to `last`, of kStep entries each.
struct Share {
  const int32_t* list;
  int32_t paired, total;  // entries in pairs, which come first, and all entries
  int32_t first, last;
};

__device__ __forceinline__ Share share_of(const AttentionParams& p, int32_t tok, int32_t split) {
  const int4 c = __ldg(p.counts + tok);
  const int32_t ring = p.with_ring ? c.x : 0;
  Share s;
  s.list = p.lists + static_cast<int64_t>(tok) * p.stride + p.ring_entries - ring;
  s.paired = ring + c.y;
  s.total = ring + c.z;
  const int32_t steps = (s.total + kStep - 1) / kStep;
  s.first = steps * split / p.splits;
  s.last = steps * (split + 1) / p.splits;
  return s;
}

__device__ __forceinline__ float half_at(uint32_t w, int hi) {
  const half2 h = *reinterpret_cast<const half2*>(&w);
  return __half2float(hi ? h.y : h.x);
}

__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) {
  const half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 halves_of(const float (&x)[8]) {
  return make_uint4(half2_bits(x[0], x[1]), half2_bits(x[2], x[3]), half2_bits(x[4], x[5]), half2_bits(x[6], x[7]));
}

// Where a block writes 8 values of a head, and the size of its sum of weights if a token has several blocks.
template <bool kSplits>
__device__ __forceinline__ void write_out(const AttentionParams& p, int32_t tok, int32_t split, int head, int col8,
                                          const float (&x)[8]) {
  const int64_t part = kSplits ? static_cast<int64_t>(tok) * p.splits + split : static_cast<int64_t>(tok);
  (kSplits ? p.split_out : p.out)[(part * p.heads + head) * (kLatent / 8) + col8] = halves_of(x);
}

__device__ __forceinline__ void write_lse(const AttentionParams& p, int32_t tok, int32_t split, int head, float ref,
                                          float sum) {
  p.split_lse[(static_cast<int64_t>(tok) * p.splits + split) * p.heads + head] =
      sum > 0.0f ? ref + __log2f(sum) : -INFINITY;
}

// Joins the splits of one (token, head): their means, weighted by their share of the softmax. All loads go out
// together, so a thread waits for the memory once.
__global__ __launch_bounds__(kLatent / 8) void mla_sparse_join_kernel(AttentionParams p) {
  constexpr int kTogether = 10;
  const int32_t at = static_cast<int32_t>(blockIdx.x), tok = at / p.heads, head = at % p.heads;
  const int64_t first = static_cast<int64_t>(tok) * p.splits * p.heads + head;
  float ref = -INFINITY, total = 0.0f, x[8] = {};
  for (int from = 0; from < p.splits; from += kTogether) {
    float lse[kTogether];
    uint4 v[kTogether];
#pragma unroll
    for (int s = 0; s < kTogether; ++s) {
      const int64_t part = first + static_cast<int64_t>(from + s) * p.heads;
      const bool there = from + s < p.splits;
      lse[s] = there ? __ldg(p.split_lse + part) : -INFINITY;
      v[s] = there ? __ldg(p.split_out + part * (kLatent / 8) + threadIdx.x) : make_uint4(0u, 0u, 0u, 0u);
    }
    float top = ref;
#pragma unroll
    for (int s = 0; s < kTogether; ++s) top = fmaxf(top, lse[s]);
    if (top == -INFINITY) continue;
    if (from > 0) {  // what is there so far, against the new reference
      const float keep = fast_exp2(ref - top);
      total *= keep;
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= keep;
    }
    ref = top;
#pragma unroll
    for (int s = 0; s < kTogether; ++s) {
      const float w = lse[s] > -INFINITY ? fast_exp2(lse[s] - ref) : 0.0f;
      const uint32_t u[4] = {v[s].x, v[s].y, v[s].z, v[s].w};
      total += w;
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] += w * half_at(u[i >> 1], i & 1);
    }
  }
  const float f = total > 0.0f ? 1.0f / total : 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= f;
  p.out[static_cast<int64_t>(at) * (kLatent / 8) + threadIdx.x] = halves_of(x);
}

}  // namespace onecat::mla_sparse
