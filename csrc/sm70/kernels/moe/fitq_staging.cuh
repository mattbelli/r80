// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ SM70 staging helpers: typed 8-wide loads and stores, INT8 rounding, sums over a
// block and an exclusive scan.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::fitq {

__device__ __forceinline__ bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ void load8(const __nv_bfloat16* p, bool vec,
                                      float* f) {
  if (vec) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[2 * q] = __uint_as_float(w[q] << 16);
      f[2 * q + 1] = __uint_as_float(w[q] & 0xffff0000u);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = __bfloat162float(p[j]);
  }
}

__device__ __forceinline__ void load8(const half* p, bool vec, float* f) {
  if (vec) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 pair =
          __half22float2(*reinterpret_cast<const __half2*>(&w[q]));
      f[2 * q] = pair.x;
      f[2 * q + 1] = pair.y;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = __half2float(p[j]);
  }
}

__device__ __forceinline__ void load8(const float* p, float* f) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
  f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

__device__ __forceinline__ int i8_quant(float y, float qs) {
  return max(-127, min(127, __float2int_rn(y * qs)));
}

__device__ __forceinline__ void store8_i8(unsigned char* q8, int k0,
                                          const int* q) {
  const uint32_t w0 = uint32_t(uint8_t(int8_t(q[0]))) |
                      (uint32_t(uint8_t(int8_t(q[1]))) << 8) |
                      (uint32_t(uint8_t(int8_t(q[2]))) << 16) |
                      (uint32_t(uint8_t(int8_t(q[3]))) << 24);
  const uint32_t w1 = uint32_t(uint8_t(int8_t(q[4]))) |
                      (uint32_t(uint8_t(int8_t(q[5]))) << 8) |
                      (uint32_t(uint8_t(int8_t(q[6]))) << 16) |
                      (uint32_t(uint8_t(int8_t(q[7]))) << 24);
  *reinterpret_cast<uint2*>(q8 + k0) = make_uint2(w0, w1);
}

// OutMode: 0 = BF16, 1 = FP16, 2 = FP32
// What a reader of the output finds in place of `val`.
template <int OutMode>
__device__ __forceinline__ float as_stored(float val) {
  if constexpr (OutMode == 0) return __bfloat162float(__float2bfloat16_rn(val));
  if constexpr (OutMode == 1) return __half2float(__float2half_rn(val));
  return val;
}

template <int OutMode>
__device__ __forceinline__ void store1_out(void* out, int64_t idx, float val) {
  if constexpr (OutMode == 0) {
    static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(val);
  } else if constexpr (OutMode == 1) {
    static_cast<half*>(out)[idx] = __float2half_rn(val);
  } else {
    static_cast<float*>(out)[idx] = val;
  }
}

template <int OutMode>
__device__ __forceinline__ void store8_out(void* out, int64_t off, bool vec,
                                           const float* sum) {
  if constexpr (OutMode == 0) {
    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out) + off;
    if (vec) {
      uint32_t w[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        w[q] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(sum[2 * q]))) |
               (uint32_t(__bfloat16_as_ushort(
                    __float2bfloat16_rn(sum[2 * q + 1])))
                << 16);
      }
      *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) dst[j] = __float2bfloat16_rn(sum[j]);
    }
  } else if constexpr (OutMode == 1) {
    half* dst = static_cast<half*>(out) + off;
    if (vec) {
      uint32_t w[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const half2 p = __floats2half2_rn(sum[2 * q], sum[2 * q + 1]);
        w[q] = *reinterpret_cast<const uint32_t*>(&p);
      }
      *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(sum[j]);
    }
  } else {
    float* dst = static_cast<float*>(out) + off;
    if (vec) {
      *reinterpret_cast<float4*>(dst) =
          make_float4(sum[0], sum[1], sum[2], sum[3]);
      *reinterpret_cast<float4*>(dst + 4) =
          make_float4(sum[4], sum[5], sum[6], sum[7]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) dst[j] = sum[j];
    }
  }
}

template <int kVals>
__device__ __forceinline__ float lane_peak(const float (&v)[kVals]) {
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < kVals; ++i) peak = fmaxf(peak, fabsf(v[i]));
  return peak;
}

template <int kBlockWarps>
__device__ __forceinline__ float block_peak(float peak, int lane, int warp) {
  __shared__ float warp_peaks[kBlockWarps];
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
  if (lane == 0) warp_peaks[warp] = peak;
  __syncthreads();
  float row = warp_peaks[0];
#pragma unroll
  for (int w = 1; w < kBlockWarps; ++w) row = fmaxf(row, warp_peaks[w]);
  return row;
}

template <int kBlockWarps>
__device__ __forceinline__ int block_isum(int v, int lane, int warp) {
  __shared__ int warp_sums[kBlockWarps];
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();
  int row = 0;
#pragma unroll
  for (int w = 0; w < kBlockWarps; ++w) row += warp_sums[w];
  return row;
}

__device__ __forceinline__ void block_scan2(int a, int b, int& a_before,
                                            int& b_before, int& a_total,
                                            int& b_total) {
  __shared__ int warp_a[32];
  __shared__ int warp_b[32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  int x = a;
  int y = b;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int xu = __shfl_up_sync(0xffffffffu, x, d);
    const int yu = __shfl_up_sync(0xffffffffu, y, d);
    if (lane >= d) {
      x += xu;
      y += yu;
    }
  }
  if (lane == 31) {
    warp_a[warp] = x;
    warp_b[warp] = y;
  }
  __syncthreads();
  if (warp == 0) {
    int wx = lane < warps ? warp_a[lane] : 0;
    int wy = lane < warps ? warp_b[lane] : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int xu = __shfl_up_sync(0xffffffffu, wx, d);
      const int yu = __shfl_up_sync(0xffffffffu, wy, d);
      if (lane >= d) {
        wx += xu;
        wy += yu;
      }
    }
    warp_a[lane] = wx;
    warp_b[lane] = wy;
  }
  __syncthreads();
  a_before = x - a + (warp > 0 ? warp_a[warp - 1] : 0);
  b_before = y - b + (warp > 0 ? warp_b[warp - 1] : 0);
  a_total = warp_a[warps - 1];
  b_total = warp_b[warps - 1];
}

__device__ __forceinline__ float swiglu_down_input(float g, float u,
                                                   float gate_sign,
                                                   float up_sign,
                                                   float down_suh,
                                                   float limit) {
  float gv = __fmul_rn(g, gate_sign);
  float uv = __fmul_rn(u, up_sign);
  if (limit > 0.0f) {
    gv = fminf(gv, limit);
    uv = fminf(fmaxf(uv, -limit), limit);
  }
  const float silu = gv / __fadd_rn(1.0f, expf(-gv));
  return __fmul_rn(__fmul_rn(silu, uv), down_suh);
}

}  // namespace onecat::fitq
