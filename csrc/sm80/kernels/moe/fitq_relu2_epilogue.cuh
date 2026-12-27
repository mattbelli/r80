// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — what follows each FITQ trellis GEMM: sign and scale vectors,
// Hadamard rotations, clamped ReLU^2, and the INT8 operand of the next GEMM.
//   - 8-row decode tiles rotate one row per warp with register shuffles (FP32).
//   - Prefill tiles rotate eight rows per warp on the tensor cores: H64 = H4 x H16
//     with H16 as an m16n8k16 operand, which carries the sign and scale vectors.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include "fitq_common.cuh"
#include "fitq_gemm.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::fitq::relu2 {

constexpr int kChunk = 64;     // inputs per pipeline stage and per INT8 scale
constexpr int kColBlock = 128; // output columns per CTA

// Operand row: [kmax INT8][scales][offsets], one float per 64 inputs each.
__host__ __device__ constexpr int64_t meta_stride(int64_t kmax) {
  return align16(kmax / kChunk * 4);
}
__host__ __device__ constexpr int64_t row_stride(int64_t kmax) {
  return kmax + 2 * meta_stride(kmax);
}

struct W1Tile;
struct W2Tile;

struct GemmArgs {
  const uint32_t* items;
  const W1Tile* w1;
  const W2Tile* w2;
  const int32_t* sorted;  // [assignments], row -> assignment
  const uint8_t* pool;
  const uint8_t* src;
  uint8_t* dst;      // W1: operand rows of W2. W2: route slots.
  int32_t src_kmax;
  int32_t dst_kmax;
  int32_t hidden;
  int32_t top_k;
  float limit;
  float next_centre;
};

template <class S>
struct Block {
  uint32_t smem;
  uint32_t meta;       // smem address of the per-row scales
  uint32_t meta_row;   // bytes between rows (scales then offsets)
  int chunks;
  int rows;
  int cols;            // 64 or 128 live columns
  int first;           // operand row index of row 0
  int col0;            // first output column
  float unit;
};

__device__ __forceinline__ float ldsf(uint32_t at) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(at));
  return v;
}

// In-register bit 0 plus five shuffles: normalised H64 over 2 values x 32 lanes.
__device__ __forceinline__ void hadamard64(float (&v)[2], int lane) {
  const float a = v[0] + v[1];
  const float b = v[0] - v[1];
  v[0] = a;
  v[1] = b;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const bool upper = (lane & d) != 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], d);
      v[i] = upper ? (o - v[i]) : (v[i] + o);
    }
  }
  v[0] *= 0.125f;
  v[1] *= 0.125f;
}

// H128 with columns 4 * lane + i.
__device__ __forceinline__ void hadamard128_quad(float (&v)[4], int lane) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1];
  const float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const bool upper = (lane & d) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], d);
      v[i] = upper ? (o - v[i]) : (v[i] + o);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= hadamard_scale<128>();
}

__device__ __forceinline__ float flip(float v, uint32_t sign_bit31) {
  return __uint_as_float(__float_as_uint(v) ^ (sign_bit31 & 0x80000000u));
}

// Row correction centre * sum(q) * scale, summed over chunks in a fixed tree.
__device__ __forceinline__ float row_offset(uint32_t at, int chunks, int lane) {
  float s = 0.0f;
  for (int c = lane; c < chunks; c += 32) s += ldsf(at + 4u * c);
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
  return s;
}

// Route slots: FP32 from 8-row tiles, FP16 from prefill tiles.
template <class S>
__device__ __forceinline__ void store_slot(const GemmArgs& p, int64_t at,
                                           float v0, float v1, float v2,
                                           float v3) {
  if constexpr (S::kRows == 8) {
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(p.dst) + at) =
        make_float4(v0, v1, v2, v3);
  } else {
    const half2 a = __floats2half2_rn(v0, v1);
    const half2 b = __floats2half2_rn(v2, v3);
    *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.dst) + at) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&a),
                   *reinterpret_cast<const uint32_t*>(&b));
  }
}

// Collects a CTA's sums as one FP32 matrix, [row][128 columns], in shared memory.
template <int kG, class S>
__device__ __forceinline__ float* gather_rows(
    const Block<S>& b, const float (&facc)[S::kTPW][kG][4]) {
  constexpr int TPW = S::kTPW;
  extern __shared__ __align__(16) unsigned char fitq_smem[];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int t2 = 2 * (lane & 3);
  float* const mat = reinterpret_cast<float*>(fitq_smem);
#pragma unroll
  for (int g = 0; g < kG; ++g)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int r = 8 * g + t2 + c;
      if (r < b.rows) {
#pragma unroll
        for (int j = 0; j < TPW; ++j) {
          float* const at =
              mat + r * kColBlock + (warp * TPW + j) * 16 + (lane >> 2);
          at[0] = facc[j][g][c];
          at[8] = facc[j][g][2 + c];
        }
      }
    }
  __syncthreads();

  return mat;
}

// FP32 path for 8-row tiles: one warp per half row.
template <int kG, class S>
__device__ __forceinline__ void finish_first(
    const GemmArgs& p, const Block<S>& b, const float (&facc)[S::kTPW][kG][4]) {
  extern __shared__ __align__(16) unsigned char fitq_smem[];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  float* const mat = gather_rows<kG>(b, facc);
  const uint16_t* const svh =
      reinterpret_cast<const uint16_t*>(fitq_smem + S::kSvh);
  const uint32_t off_at = b.meta + b.meta_row / 2;
  const uint32_t* const isign =
      reinterpret_cast<const uint32_t*>(fitq_smem + S::kSign);
  // One warp per half row: its 64 columns are one rotation and one INT8 group.
  for (int u = warp; u < 2 * b.rows; u += S::kWarps) {
    const int r = u >> 1;
    const int c0 = (u & 1) * 64 + 2 * lane;
    if ((u & 1) * 64 >= b.cols) continue;
    const float off = row_offset(off_at + r * b.meta_row, b.chunks, lane);
    const uint32_t sv = *reinterpret_cast<const uint32_t*>(svh + c0);
    const uint32_t bits = isign[c0 >> 5] >> (c0 & 31);
    const float2 raw = *reinterpret_cast<const float2*>(mat + r * kColBlock + c0);
    const float2 sr = __half22float2(*reinterpret_cast<const half2*>(&sv));
    float v[2] = {(raw.x - off) * (b.unit * fabsf(sr.x)),
                  (raw.y - off) * (b.unit * fabsf(sr.y))};
    hadamard64(v, lane);
    const uint32_t osign[2] = {sv << 16, sv};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float y = flip(v[i], osign[i]);
      if (p.limit > 0.0f) y = p.limit * tanhf(y / p.limit);
      y = fmaxf(y, 0.0f);
      v[i] = flip(y * y, bits << (31 - i));
    }
    hadamard64(v, lane);
    float peak = fmaxf(fabsf(v[0]), fabsf(v[1]));
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float qs = peak > 0.0f ? 127.0f / peak : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v[0] * qs)));
    const int q1 = max(-127, min(127, __float2int_rn(v[1] * qs)));
    int sum = q0 + q1;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
      sum += __shfl_xor_sync(0xffffffffu, sum, d);
    uint8_t* const row =
        p.dst + static_cast<int64_t>(b.first + r) * row_stride(p.dst_kmax);
    *reinterpret_cast<uint16_t*>(row + b.col0 + c0) =
        static_cast<uint16_t>((q0 & 0xFF) | ((q1 & 0xFF) << 8));
    if (lane == 0) {
      const float scale = peak * (1.0f / 127.0f);
      float* const m = reinterpret_cast<float*>(row + p.dst_kmax);
      const int k = (b.col0 + c0) / kChunk;
      m[k] = scale;
      m[meta_stride(p.dst_kmax) / 4 + k] =
          p.next_centre * static_cast<float>(sum) * scale;
    }
  }
}

// Sign bits of H16 for this lane of the m16n8k16 tile operand: rows g and g + 8
// at columns 2c and 2c + 1. Row g + 8 differs only in columns 8-15, where it flips.
__device__ __forceinline__ uint32_t h16_signs(int lane) {
  const int g = lane >> 2;
  const int k = 2 * (lane & 3);
  return (static_cast<uint32_t>(__popc(g & k) & 1) << 15) |
         (static_cast<uint32_t>(__popc(g & (k + 1)) & 1) << 31);
}

// c[16 outputs x 8 rows] = H16 diag(w) v^T for one block of 16 columns.
__device__ __forceinline__ void h16_mma(float (&c)[4], const uint32_t (&w)[2],
                                        uint32_t v0, uint32_t v1) {
  c[0] = c[1] = c[2] = c[3] = 0.0f;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%4,%5,%6}, {%7,%8}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(w[0]), "r"(w[1]), "r"(w[1] ^ 0x80008000u), "r"(v0), "r"(v1));
}

__device__ __forceinline__ float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Unnormalised H64 of eight rows x 64 columns held as FP16 at `at`, one 256-byte
// line per row. v[a][i]: column 16 * a + 8 * (i >> 1) + (lane >> 2), row
// 2 * (lane & 3) + (i & 1).
__device__ __forceinline__ void h64_tensor(float (&v)[4][4],
                                           const uint32_t (&w)[4][2],
                                           uint32_t at, int lane) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t x[4];
    detail::ldmatrix4_at(
        at + (lane & 7) * 256 + (((4 * h + (lane >> 3)) ^ (lane & 7)) * 16), x);
    h16_mma(v[2 * h], w[2 * h], x[0], x[1]);
    h16_mma(v[2 * h + 1], w[2 * h + 1], x[2], x[3]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float s0 = v[0][i] + v[1][i], d0 = v[0][i] - v[1][i];
    const float s1 = v[2][i] + v[3][i], d1 = v[2][i] - v[3][i];
    v[0][i] = s0 + s1;
    v[1][i] = d0 + d1;
    v[2][i] = s0 - s1;
    v[3][i] = d0 - d1;
  }
}

// Same result as finish_first up to FP16 rounding (about 5e-4), which is an order
// of magnitude below the INT8 step that follows.
template <int kG, class S>
__device__ __forceinline__ void finish_first_tensor(
    const GemmArgs& p, const Block<S>& b, const float (&facc)[S::kTPW][kG][4]) {
  constexpr int TPW = S::kTPW;
  extern __shared__ __align__(16) unsigned char fitq_smem[];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int g8 = lane >> 2;
  const int c4 = lane & 3;
  // FP16 line `y` of a row group, 16-byte vector `v`: neighbours in y take
  // different banks.
  const auto half_at = [&](int g, int y, int v) {
    return reinterpret_cast<half*>(fitq_smem + g * 2048 + y * 256 +
                                   ((v ^ y) * 16));
  };
  constexpr float kPre = 1.0f / 64.0f;  // keeps any plausible row inside FP16
  const uint32_t off_at = b.meta + b.meta_row / 2;
#pragma unroll
  for (int g = 0; g < kG; ++g) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int y = 2 * c4 + i;
      const uint32_t row_at = off_at + (8 * g + y) * b.meta_row;
      float off = 0.0f;
      for (int c = g8; c < b.chunks; c += 8) off += ldsf(row_at + 4u * c);
#pragma unroll
      for (int d = 4; d < 32; d <<= 1) off += __shfl_xor_sync(0xffffffffu, off, d);
#pragma unroll
      for (int j = 0; j < TPW; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          half_at(g, y, 2 * (warp * TPW + j) + h)[g8] =
              __float2half_rn((facc[j][g][i + 2 * h] - off) * (b.unit * kPre));
    }
  }
  __syncthreads();

  const int u = warp & 1;  // 64-column half: one rotation, one INT8 scale
  if (u * 64 >= b.cols) return;
  const uint16_t* const svh =
      reinterpret_cast<const uint16_t*>(fitq_smem + S::kSvh) + 64 * u;
  const uint32_t* const isign =
      reinterpret_cast<const uint32_t*>(fitq_smem + S::kSign) + 2 * u;
  const bool clamp = p.limit > 0.0f;
  const float limit = clamp ? p.limit : 16.0f;
  const uint32_t m = h16_signs(lane);
  uint32_t w1[4][2];
  uint32_t w2[4][2];
  float f[4][2];
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k = 16 * a + 8 * h;
      const uint32_t sr = *reinterpret_cast<const uint32_t*>(svh + k + 2 * c4);
      const uint32_t bits = isign[a >> 1] >> ((k & 31) + 2 * c4);
      w1[a][h] = (sr & 0x7FFF7FFFu) ^ m;
      w2[a][h] = 0x3C003C00u ^ m ^ ((bits & 1u) << 15) ^ ((bits & 2u) << 30);
      f[a][h] = flip(1.0f / (8.0f * kPre * limit),
                     static_cast<uint32_t>(svh[k + g8]) << 16);
    }

  constexpr float kMagic = 12582912.0f;  // 1.5 * 2^23: rounds into the low bits
#pragma unroll 1
  for (int g = warp >> 1; g < kG; g += S::kWarps / 2) {
    const uint32_t at = b.smem + g * 2048 + u * 128;
    float v[4][4];
    h64_tensor(v, w1, at, lane);
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float t = fmaxf(v[a][i] * f[a][i >> 1], 0.0f);
        if (clamp) t = tanh_approx(t);
        half_at(g, 2 * c4 + (i & 1), 8 * u + 2 * a + (i >> 1))[g8] =
            __float2half_rn(t * t);
      }
    __syncwarp();
    h64_tensor(v, w2, at, lane);

    float peak[2] = {0.0f, 0.0f};
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int i = 0; i < 4; ++i) peak[i & 1] = fmaxf(peak[i & 1], fabsf(v[a][i]));
#pragma unroll
    for (int d = 4; d < 32; d <<= 1)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        peak[i] = fmaxf(peak[i], __shfl_xor_sync(0xffffffffu, peak[i], d));
    const float qs[2] = {peak[0] > 0.0f ? 127.0f / peak[0] : 0.0f,
                         peak[1] > 0.0f ? 127.0f / peak[1] : 0.0f};
    float sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float t = fmaf(v[a][i], qs[i & 1], kMagic);
        sum[i & 1] += t - kMagic;
        fitq_smem[g * 2048 + u * 128 + (2 * c4 + (i & 1)) * 256 +
                  ((a ^ c4) * 16) + 8 * (i >> 1) + g8] =
            static_cast<unsigned char>(__float_as_uint(t));
      }
#pragma unroll
    for (int d = 4; d < 32; d <<= 1)
#pragma unroll
      for (int i = 0; i < 2; ++i) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], d);
    __syncwarp();

    const int col = b.col0 + 64 * u;
    if (g8 == 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = 8 * g + 2 * c4 + i;
        if (r >= b.rows) continue;
        const float scale = peak[i] * (limit * limit / (8.0f * 127.0f));
        float* const meta = reinterpret_cast<float*>(
            p.dst + static_cast<int64_t>(b.first + r) * row_stride(p.dst_kmax) +
            p.dst_kmax);
        meta[col / kChunk] = scale;
        meta[meta_stride(p.dst_kmax) / 4 + col / kChunk] =
            p.next_centre * sum[i] * scale;
      }
    }
    if (8 * g + g8 < b.rows) {
      *reinterpret_cast<uint4*>(
          p.dst +
          static_cast<int64_t>(b.first + 8 * g + g8) * row_stride(p.dst_kmax) +
          col + 16 * c4) =
          *reinterpret_cast<const uint4*>(fitq_smem + g * 2048 + u * 128 +
                                          g8 * 256 + ((c4 ^ (g8 >> 1)) * 16));
    }
  }
}

// Second projection: scale, rotate over 128 columns, write one route slot per row.
template <int kG, class S, class SlotOf>
__device__ __forceinline__ void finish_second(
    const GemmArgs& p, const Block<S>& b, const float (&facc)[S::kTPW][kG][4],
    const SlotOf& slot_of) {
  extern __shared__ __align__(16) unsigned char fitq_smem[];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  float* const mat = gather_rows<kG>(b, facc);
  const uint16_t* const svh =
      reinterpret_cast<const uint16_t*>(fitq_smem + S::kSvh);
  const uint32_t off_at = b.meta + b.meta_row / 2;
  for (int r = warp; r < b.rows; r += S::kWarps) {
    if (b.chunks == 0) {  // no neurons on this rank
      store_slot<S>(p, static_cast<int64_t>(slot_of(r)) * p.hidden + b.col0 +
                           4 * lane, 0.0f, 0.0f, 0.0f, 0.0f);
      continue;
    }
    const float off = row_offset(off_at + r * b.meta_row, b.chunks, lane);
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + 4 * lane);
    const float4 raw =
        *reinterpret_cast<const float4*>(mat + r * kColBlock + 4 * lane);
    const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
    float v[4] = {(raw.x - off) * (b.unit * fabsf(s0.x)),
                  (raw.y - off) * (b.unit * fabsf(s0.y)),
                  (raw.z - off) * (b.unit * fabsf(s1.x)),
                  (raw.w - off) * (b.unit * fabsf(s1.y))};
    hadamard128_quad(v, lane);
    v[0] = flip(v[0], sv.x << 16);
    v[1] = flip(v[1], sv.x);
    v[2] = flip(v[2], sv.y << 16);
    v[3] = flip(v[3], sv.y);
    store_slot<S>(p, static_cast<int64_t>(slot_of(r)) * p.hidden + b.col0 +
                         4 * lane, v[0], v[1], v[2], v[3]);
  }
}

}  // namespace onecat::fitq::relu2
