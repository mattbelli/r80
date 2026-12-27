// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Vision: attention over whole pictures on the tensor cores, for heads with 64 values.
//
// All patches of a picture see each other. A block has kWarps warps with 16 queries each, all of one head, and goes through
// the keys of a picture in steps of 4 per warp:
//   scores:  a warp multiplies its queries, which stay in registers, by 16 keys in shared memory.
//   weights: 2^(score - ref) with a reference per query that stays until a score passes it by kMargin. Then the query's sums
//            shrink to the size they have with the new one.
//   sums:    the weights as FP16 times the values. Meanwhile keys and values of the next step come from L2 into registers.
// mma.m8n8k4 is four independent 8 x 8 x 4 products, one per quad = lane / 4 % 4. Quad = group + 2 * side: `group` is the half of
// the queries, `side` picks 8 of 16 keys or value columns. In its product a lane has row (operand A) or column (operand B)
// r = lane % 4 + 4 * (lane / 16) with all 4 inner values, and of the result the rows (lane & 1) + 2 * (e >> 1 & 1) +
// 4 * (lane / 16) and the columns (lane & 2) + (e & 1) + 4 * (e >> 2), e = 0..7.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include "../common/sm70_common.cuh"

namespace onecat::vit {

constexpr int kDim = 64, kWarps = 8, kThreads = 32 * kWarps, kRows = 16;  // queries per warp
constexpr int kBlockRows = kRows * kWarps, kStep = 4 * kWarps;            // keys per step
constexpr int kPart = 16, kFetchPart = 0;                                 // keys that a warp multiplies at once
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kToHalf = 64.0f * 1.92592994438723585305597794258e-34f;  // 2^-112: FP32 bits >> 13 are FP16 bits then
constexpr float kMargin = 8.0f;  // log2 by which a score may pass the reference of its query

struct alignas(16) KeyStep {
  uint4 key[kStep / 16][kDim / 8][16];  // operand B, two at a time: 8 values of a key
  uint4 value[kStep / 8][kDim];         // operand B, two at a time: one value of 8 keys
};

struct AttentionParams {
  const uint4 *q, *k, *v;  // [patches][heads][8] FP16
  const int32_t* starts;   // [pictures + 1], the first patch of each
  uint32_t* out;           // [patches][heads][32] FP16 pairs
  int32_t patches, pictures, heads;  // patches * heads < 2^26
  float to_log2;           // from a dot product to the exponent of a weight
};

// The first picture that ends behind patch `at`.
__device__ __forceinline__ int32_t first_picture(int32_t at, const int32_t* __restrict__ starts, int32_t pictures) {
  int32_t lo = 0, hi = pictures - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (__ldg(starts + mid + 1) <= at) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ float power_of_2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Two weights as FP16 with 64 times their size. The shorter (a >> 13) | ((b << 3) & 0xFFFF0000) loses b here in ptxas 12.9.
__device__ __forceinline__ uint32_t halves(float x, float y) {
  const uint32_t a = __float_as_uint(x * kToHalf) + 0x1000u, b = __float_as_uint(y * kToHalf) + 0x1000u;
  return __byte_perm(a >> 13, b >> 13, 0x5410u);
}

__device__ __forceinline__ void mma(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  ONECAT_SM70_MMA_M8N8K4_F32(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], a0, a1, b0, b1);
}

// What a lane works on.
struct Place {
  int warp, lane, side, r;
  int32_t head, first, last, group;

  // From numbers that are new to the compiler if `again`, so that nothing about them stays in registers during a long loop.
  __device__ __forceinline__ Place(int32_t patches, bool again) {
    uint32_t thread = threadIdx.x, tile = blockIdx.x, row = blockIdx.y;
    if (again) asm volatile("mov.u32 %0, %%tid.x;\n\tmov.u32 %1, %%ctaid.x;\n\tmov.u32 %2, %%ctaid.y;" : "=r"(thread), "=r"(tile), "=r"(row));
    warp = static_cast<int>(thread >> 5);
    lane = static_cast<int>(thread & 31);
    side = lane >> 3 & 1;
    r = (lane & 3) + ((lane & 16) >> 2);
    head = static_cast<int32_t>(row);
    first = static_cast<int32_t>(tile) * kBlockRows;
    last = min(first + kBlockRows, patches);
    group = first + kRows * warp + 2 * (lane & 4);
  }

  // Results are of the queries low() and low() + 2.
  __device__ __forceinline__ int32_t low() const { return group + (lane & 1) + 4 * (lane >> 4); }
};

__global__ __launch_bounds__(kThreads, 2) void picture_attention_kernel(AttentionParams p) {
  __shared__ KeyStep s_step[2];
  const Place at_start(p.patches, false);
  const int warp = at_start.warp, lane = at_start.lane, side = at_start.side, r = at_start.r;
  const int32_t head = at_start.head, last = at_start.last, own = at_start.group + r;

  uint4 q[kDim / 8];
#pragma unroll
  for (int i = 0; i < kDim / 8; ++i) {
    q[i] = own < last ? __ldg(p.q + (own * p.heads + head) * (kDim / 8) + i) : make_uint4(0u, 0u, 0u, 0u);
  }

  int32_t to;  // the end of a picture
  for (int32_t from = __ldg(p.starts + first_picture(at_start.first, p.starts, p.pictures)); from < last; from = to) {
    to = __ldg(p.starts + first_picture(from, p.starts, p.pictures) + 1);

    // A warp brings 4 keys of a step: a lane 8 values of one key, and two values of all four.
    uint4 key_piece;
    uint32_t value_piece[4];
    const auto fetch = [&](int32_t at) {
      const int32_t row = at + 4 * warp, key = row + (lane >> 3);
      key_piece = key < to ? __ldg(p.k + (key * p.heads + head) * (kDim / 8) + (lane & 7)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        value_piece[m] = row + m < to ? __ldg(reinterpret_cast<const uint32_t*>(p.v) + ((row + m) * p.heads + head) * (kDim / 2) + lane) : 0u;
      }
    };
    const auto store = [&](KeyStep& s, int warp, int lane) {
      const int at = 4 * warp + (lane >> 3);
      s.key[at >> 4][lane & 7][at & 15] = key_piece;
      const uint32_t* const w = value_piece;
      uint2* const to_values = reinterpret_cast<uint2*>(&s.value[warp >> 1][2 * lane]) + (warp & 1);
      to_values[0] = make_uint2(__byte_perm(w[0], w[1], 0x5410u), __byte_perm(w[2], w[3], 0x5410u));
      to_values[2] = make_uint2(__byte_perm(w[0], w[1], 0x7632u), __byte_perm(w[2], w[3], 0x7632u));
    };

    // o[c]: columns 16c + 8 * side + those of an MMA result. A query outside of the picture gets no weight.
    float o[kDim / 16][8] = {}, ref[2], sum[2] = {};
    const Place place(p.patches, true);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int32_t row = place.low() + 2 * h;
      ref[h] = row >= from && row < min(to, place.last) ? -INFINITY : INFINITY;
    }
    fetch(from);
    store(s_step[0], place.warp, place.lane);
    __syncthreads();
    int now = 0;
    for (int32_t at = from; at < to; at += kStep, now ^= 1) {
      const KeyStep& in = s_step[now];
#pragma unroll
      for (int part = 0; part < kStep / kPart; ++part) {
        float score[8] = {};
#pragma unroll
        for (int j = 0; j < kDim / 8; ++j) {
          const uint4 b = in.key[part][j][8 * side + r];
          mma(score, q[j].x, q[j].y, b.x, b.y);
          mma(score, q[j].z, q[j].w, b.z, b.w);
        }
        const int32_t start = at + kPart * part;
        const bool full = to - start >= kPart;
        float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          score[i] *= p.to_log2;
          if (!full && start + 8 * side + (lane & 2) + (i & 1) + 4 * (i >> 2) >= to) score[i] = -INFINITY;
          top[(i >> 1) & 1] = fmaxf(top[(i >> 1) & 1], score[i]);
        }
        bool far[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {  // the other lanes with the same queries
          top[h] = fmaxf(top[h], __shfl_xor_sync(0xFFFFFFFFu, top[h], 2));
          top[h] = fmaxf(top[h], __shfl_xor_sync(0xFFFFFFFFu, top[h], 8));
          far[h] = top[h] > ref[h] + kMargin;
        }
        if (__any_sync(0xFFFFFFFFu, far[0] || far[1])) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float keep = far[h] ? power_of_2(ref[h] - top[h]) : 1.0f;
            if (far[h]) ref[h] = top[h];
            sum[h] *= keep;
#pragma unroll
            for (int i = 0; i < kDim / 4; ++i) o[i >> 2][4 * ((i >> 1) & 1) + 2 * h + (i & 1)] *= keep;
          }
        }
        // Operand A is a query with four keys. A lane has two queries with two keys each: it keeps those of its own query and
        // swaps the others with the lane that has the next two keys. `have`: keys of this lane's side, `got`: of the other one.
        uint2 have[2], got[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint32_t word[2];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float w0 = power_of_2(score[4 * i + 2 * h] - ref[h]), w1 = power_of_2(score[4 * i + 2 * h + 1] - ref[h]);
            sum[h] += w0 + w1;
            word[h] = halves(w0, w1);
          }
          const bool second = (lane & 2) != 0;
          const uint32_t mine = second ? word[1] : word[0], next = __shfl_xor_sync(0xFFFFFFFFu, second ? word[0] : word[1], 2);
          have[i] = second ? make_uint2(next, mine) : make_uint2(mine, next);
          got[i] = make_uint2(__shfl_xor_sync(0xFFFFFFFFu, have[i].x, 8), __shfl_xor_sync(0xFFFFFFFFu, have[i].y, 8));
        }
        if (part == kFetchPart && at + kStep < to) fetch(at + kStep);
#pragma unroll
        for (int of = 0; of < 2; ++of) {  // the keys of side 0, then those of side 1
          const uint2 a = of == side ? have[0] : got[0], next = of == side ? have[1] : got[1];
          const uint4* const from_values = &in.value[2 * part + of][8 * side + r];
#pragma unroll
          for (int c = 0; c < kDim / 16; ++c) {
            const uint4 b = from_values[16 * c];
            mma(o[c], a.x, a.y, b.x, b.y);
            mma(o[c], next.x, next.y, b.z, b.w);
          }
        }
      }
      if (at + kStep < to) store(s_step[now ^ 1], warp, lane);
      __syncthreads();
    }

    const Place behind(p.patches, true);
    const int32_t begin = __ldg(p.starts + first_picture(to - 1, p.starts, p.pictures));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 2);
      sum[h] += __shfl_xor_sync(0xFFFFFFFFu, sum[h], 8);
      const int32_t query = behind.low() + 2 * h;
      if (query < begin || query >= min(to, behind.last)) continue;
      const float f = 1.0f / (64.0f * sum[h]);
      uint32_t* const row = p.out + (query * p.heads + behind.head) * (kDim / 2) + 4 * behind.side + ((behind.lane & 2) >> 1);
#pragma unroll
      for (int i = 0; i < kDim / 8; ++i) {
        const float* const x = &o[i >> 1][4 * (i & 1) + 2 * h];
        const half2 two = __floats2half2_rn(x[0] * f, x[1] * f);
        row[8 * (i >> 1) + 2 * (i & 1)] = *reinterpret_cast<const uint32_t*>(&two);
      }
    }
  }
}

}  // namespace onecat::vit
