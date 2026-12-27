// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Ampere SM80 HBM-Saturating BF16 Skinny GEMV.
// Adapted from vllm-mistral5 ga100_bf16_gemv.cu with full M batch-chunking,
// alignment/shape guards, __launch_bounds__, optional alpha, and BF16/FP32 output.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"

#include <cuda_bf16.h>

namespace {

__device__ __forceinline__ float dot8_bf16(uint4 wv, uint4 xv) {
  const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
  const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 wf = __bfloat1622float2(wb[i]);
    const float2 xf = __bfloat1622float2(xb[i]);
    s = fmaf(wf.x, xf.x, s);
    s = fmaf(wf.y, xf.y, s);
  }
  return s;
}

template <bool BiasFp32>
__device__ __forceinline__ float load_bf16_gemv_bias(const void* bias, int n) {
  if (bias == nullptr) return 0.0f;
  if constexpr (BiasFp32) {
    return __ldg(static_cast<const float*>(bias) + n);
  } else {
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(bias) + n));
  }
}

template <typename OutT>
__device__ __forceinline__ void store_bf16_gemv_out(OutT* dst, float val) {
  if constexpr (std::is_same_v<OutT, float>) {
    *dst = val;
  } else {
    *dst = __float2bfloat16_rn(val);
  }
}

// Path A: Tiny-N (N <= 64): 1 CTA (256 threads = 8 warps) per output row.
template <int MAX_B, typename OutT, bool BiasFp32>
__global__ __launch_bounds__(256, 4) void sm80_bf16_gemv_tinyn_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const void* __restrict__ bias, OutT* __restrict__ y, int b_count, int k,
    int n_cols, float alpha) {
  const int n = static_cast<int>(blockIdx.x);
  if (n >= n_cols) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int k_vecs = k >> 3;

  const uint4* w_row =
      reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * k);
  float acc[MAX_B];
#pragma unroll
  for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

  for (int v = tid; v < k_vecs; v += 256) {
    const uint4 wv = __ldcs(w_row + v);
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
      if (b < b_count) {
        const uint4 xv = __ldg(
            reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * k) + v);
        acc[b] += dot8_bf16(wv, xv);
      }
    }
  }

  __shared__ float smem[MAX_B][8];
#pragma unroll
  for (int b = 0; b < MAX_B; ++b) {
    if (b < b_count) {
      float v = acc[b];
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      if (lane == 0) smem[b][warp_id] = v;
    }
  }
  __syncthreads();

  if (tid == 0) {
    const float bv = load_bf16_gemv_bias<BiasFp32>(bias, n);
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
      if (b < b_count) {
        float s = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < 8; ++w_i) s += smem[b][w_i];
        store_bf16_gemv_out(y + static_cast<size_t>(b) * n_cols + n,
                            fmaf(s, alpha, bv));
      }
    }
  }
}

// Path B: General N > 64: 4 warps/CTA, 1 warp per output row.
template <int MAX_B, typename OutT, bool BiasFp32>
__global__ __launch_bounds__(128, 8) void sm80_bf16_gemv_warp_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const void* __restrict__ bias, OutT* __restrict__ y, int b_count, int k,
    int n_cols, float alpha) {
  const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n = static_cast<int>(blockIdx.x) * 4 + warp_in_cta;
  if (n >= n_cols) return;

  const int k_vecs = k >> 3;
  const uint4* w_row =
      reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * k);
  float acc[MAX_B];
#pragma unroll
  for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

  for (int v = lane; v < k_vecs; v += 32) {
    const uint4 wv = __ldcs(w_row + v);
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
      if (b < b_count) {
        const uint4 xv = __ldg(
            reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * k) + v);
        acc[b] += dot8_bf16(wv, xv);
      }
    }
  }

  const float bv =
      (lane == 0) ? load_bf16_gemv_bias<BiasFp32>(bias, n) : 0.0f;
#pragma unroll
  for (int b = 0; b < MAX_B; ++b) {
    if (b < b_count) {
      float v = acc[b];
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      if (lane == 0) {
        store_bf16_gemv_out(y + static_cast<size_t>(b) * n_cols + n,
                            fmaf(v, alpha, bv));
      }
    }
  }
}

template <typename OutT, bool BiasFp32>
OnecatStatus launch_bf16_gemv_typed(const __nv_bfloat16* x,
                                    const __nv_bfloat16* w, const void* bias,
                                    OutT* y, int m, int n, int k, float alpha,
                                    cudaStream_t cu_stream) {
  for (int b0 = 0; b0 < m; b0 += 4) {
    const int chunk = (m - b0 < 4) ? (m - b0) : 4;
    const __nv_bfloat16* x_sub = x + static_cast<size_t>(b0) * k;
    OutT* y_sub = y + static_cast<size_t>(b0) * n;
    if (n <= 64) {
      const dim3 grid(static_cast<unsigned int>(n));
      if (chunk == 1) {
        sm80_bf16_gemv_tinyn_kernel<1, OutT, BiasFp32>
            <<<grid, 256, 0, cu_stream>>>(x_sub, w, bias, y_sub, 1, k, n,
                                          alpha);
      } else if (chunk == 2) {
        sm80_bf16_gemv_tinyn_kernel<2, OutT, BiasFp32>
            <<<grid, 256, 0, cu_stream>>>(x_sub, w, bias, y_sub, 2, k, n,
                                          alpha);
      } else {
        sm80_bf16_gemv_tinyn_kernel<4, OutT, BiasFp32>
            <<<grid, 256, 0, cu_stream>>>(x_sub, w, bias, y_sub, chunk, k, n,
                                          alpha);
      }
    } else {
      const dim3 grid(static_cast<unsigned int>((n + 3) / 4));
      if (chunk == 1) {
        sm80_bf16_gemv_warp_kernel<1, OutT, BiasFp32>
            <<<grid, 128, 0, cu_stream>>>(x_sub, w, bias, y_sub, 1, k, n,
                                          alpha);
      } else if (chunk == 2) {
        sm80_bf16_gemv_warp_kernel<2, OutT, BiasFp32>
            <<<grid, 128, 0, cu_stream>>>(x_sub, w, bias, y_sub, 2, k, n,
                                          alpha);
      } else {
        sm80_bf16_gemv_warp_kernel<4, OutT, BiasFp32>
            <<<grid, 128, 0, cu_stream>>>(x_sub, w, bias, y_sub, chunk, k, n,
                                          alpha);
      }
    }
    const OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_gemm_bf16_gemv");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace

extern "C" {

OnecatStatus onecat_gemm_bf16_gemv(OnecatSession sess,
                                   const OnecatGemmBf16GemvDesc* desc,
                                   OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_gemm_bf16_gemv: desc is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error("onecat_gemm_bf16_gemv: negative dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0 || desc->k == 0) {
    return ONECAT_OK;
  }
  if (!desc->input || !desc->weight || !desc->output) {
    onecat::detail::set_last_error(
        "onecat_gemm_bf16_gemv: input/weight/output is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((desc->k & 7) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_bf16_gemv: k (%d) must be a multiple of 8", desc->k);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (((reinterpret_cast<uintptr_t>(desc->input) |
        reinterpret_cast<uintptr_t>(desc->weight)) &
       15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_gemm_bf16_gemv: input and weight must be 16-byte aligned");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const float alpha = (desc->alpha == 0.0f) ? 1.0f : desc->alpha;
  const auto* x = static_cast<const __nv_bfloat16*>(desc->input);
  const auto* w = static_cast<const __nv_bfloat16*>(desc->weight);

  if (desc->out_fp32) {
    auto* y = static_cast<float*>(desc->output);
    if (desc->bias_fp32) {
      return launch_bf16_gemv_typed<float, true>(x, w, desc->bias, y, desc->m,
                                                 desc->n, desc->k, alpha,
                                                 cu_stream);
    }
    return launch_bf16_gemv_typed<float, false>(x, w, desc->bias, y, desc->m,
                                                desc->n, desc->k, alpha,
                                                cu_stream);
  }
  auto* y = static_cast<__nv_bfloat16*>(desc->output);
  if (desc->bias_fp32) {
    return launch_bf16_gemv_typed<__nv_bfloat16, true>(
        x, w, desc->bias, y, desc->m, desc->n, desc->k, alpha, cu_stream);
  }
  return launch_bf16_gemv_typed<__nv_bfloat16, false>(
      x, w, desc->bias, y, desc->m, desc->n, desc->k, alpha, cu_stream);
}

}  // extern "C"
