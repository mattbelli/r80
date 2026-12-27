// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Ampere SM80 Sign-Magnitude INT8 LM-Head GEMM & Packer.
// Adapted from vllm-ampere-next dsv41_lmhead_int8.cu (Apache-2.0):
//   - Lock-free S=1 split-K across CTA warps with padded SMEM reduction.
//   - Native mma.sync.aligned.m16n8k16 (both BF16 and FP16) + cp.async + ldmatrix.
//   - Direct FP32, BF16, or FP16 output epilogue, 0B register spills, CUDA-graph safe.
//   - One-shot GPU FP16 -> packed SM8 INT8 quantizer/packer (zero intermediate buf).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"
#include "sm8_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <type_traits>

namespace {

using namespace onecat::sm8;

__global__ __launch_bounds__(32) void sm8_pack_int8_weights_kernel(
    const uint8_t* __restrict__ q_sm8, uint4* __restrict__ w_out, int n,
    int k) {
  const int k16 = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int g = lane >> 2;
  const int c = lane & 3;
  const int k0 = k16 * 16;
  uint32_t wd[8];
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int col0 = tile * 64 + g + 16 * jj;
    const uint8_t* r0 = q_sm8 + static_cast<int64_t>(col0) * k + k0;
    const uint8_t* r1 = q_sm8 + static_cast<int64_t>(col0 + 8) * k + k0;
    wd[2 * jj] = static_cast<uint32_t>(r0[2 * c]) |
                 (static_cast<uint32_t>(r0[2 * c + 8]) << 8) |
                 (static_cast<uint32_t>(r0[2 * c + 1]) << 16) |
                 (static_cast<uint32_t>(r0[2 * c + 9]) << 24);
    wd[2 * jj + 1] = static_cast<uint32_t>(r1[2 * c]) |
                     (static_cast<uint32_t>(r1[2 * c + 8]) << 8) |
                     (static_cast<uint32_t>(r1[2 * c + 1]) << 16) |
                     (static_cast<uint32_t>(r1[2 * c + 9]) << 24);
  }
  uint4* dst = w_out + static_cast<int64_t>(k16) * n + tile * 64;
  dst[2 * lane] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
  dst[2 * lane + 1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
}

__global__ __launch_bounds__(32) void sm8_pack_bf16_scales_kernel(
    const __nv_bfloat16* __restrict__ s_in, uint4* __restrict__ s_out, int n,
    int ng) {
  const int kg = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  const int g = static_cast<int>(threadIdx.x);
  if (g >= 8) return;
  __nv_bfloat16 vals[8];
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int col0 = tile * 64 + g + 16 * jj;
    vals[2 * jj] = s_in[static_cast<int64_t>(col0) * ng + kg];
    vals[2 * jj + 1] = s_in[static_cast<int64_t>(col0 + 8) * ng + kg];
  }
  uint4* dst = s_out + static_cast<int64_t>(kg) * (n >> 3) + tile * 8;
  dst[g] = *reinterpret_cast<const uint4*>(vals);
}

// One-shot GPU quantizer + packer: row-major [n, k] FP16 -> SM8 packed INT8
// [k/16, n] uint4 + packed FP16 scales [ng, n/8] uint4 (zero intermediate buf).
__global__ __launch_bounds__(64, 4) void sm8_quant_pack_fp16_kernel(
    const half* __restrict__ w_fp16, uint4* __restrict__ w_out,
    uint4* __restrict__ s_out, int n, int k, int gs) {
  __shared__ uint8_t s_q[64][16];
  __shared__ half s_sc[64];

  const int kg = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  const int t = static_cast<int>(threadIdx.x);  // 0..63 (one column per thread)
  const int col = tile * 64 + t;
  const int k_grp0 = kg * gs;
  const half* const row = w_fp16 + static_cast<int64_t>(col) * k + k_grp0;

  float amax = 0.0f;
  for (int j = 0; j < gs; j += 8) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(row + j));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
  }

  const half sc_h = __float2half_rn(amax / 127.0f);
  const float sc_eff = __half2float(sc_h);
  const float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
  s_sc[t] = sc_h;
  __syncthreads();

  if (t < 8) {
    half vals[8];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int c0 = t + 16 * jj;
      vals[2 * jj] = s_sc[c0];
      vals[2 * jj + 1] = s_sc[c0 + 8];
    }
    uint4* dst_s = s_out + static_cast<int64_t>(kg) * (n >> 3) + tile * 8;
    dst_s[t] = *reinterpret_cast<const uint4*>(vals);
  }

  auto q_sm8_val = [&](float x) -> uint8_t {
    int mag = __float2int_rn(fabsf(x) * inv_sc);
    if (mag > 127) mag = 127;
    const uint8_t sgn = (x < 0.0f && mag > 0) ? 0x80u : 0x00u;
    return static_cast<uint8_t>(mag) | sgn;
  };

  const int num_k16 = gs >> 4;
  for (int k16_rel = 0; k16_rel < num_k16; ++k16_rel) {
    const int j0 = k16_rel * 16;
    const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(row + j0));
    const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(row + j0 + 8));
    const uint32_t uw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float2 fp = __half22float2(*reinterpret_cast<const half2*>(&uw[p]));
      s_q[t][2 * p] = q_sm8_val(fp.x);
      s_q[t][2 * p + 1] = q_sm8_val(fp.y);
    }
    __syncthreads();

    if (t < 32) {
      const int g = t >> 2;
      const int c = t & 3;
      uint32_t wd[8];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const int r0 = g + 16 * jj;
        const int r1 = r0 + 8;
        wd[2 * jj] = static_cast<uint32_t>(s_q[r0][2 * c]) |
                     (static_cast<uint32_t>(s_q[r0][2 * c + 8]) << 8) |
                     (static_cast<uint32_t>(s_q[r0][2 * c + 1]) << 16) |
                     (static_cast<uint32_t>(s_q[r0][2 * c + 9]) << 24);
        wd[2 * jj + 1] = static_cast<uint32_t>(s_q[r1][2 * c]) |
                         (static_cast<uint32_t>(s_q[r1][2 * c + 8]) << 8) |
                         (static_cast<uint32_t>(s_q[r1][2 * c + 1]) << 16) |
                         (static_cast<uint32_t>(s_q[r1][2 * c + 9]) << 24);
      }
      const int k16_abs = (k_grp0 >> 4) + k16_rel;
      uint4* dst_w = w_out + static_cast<int64_t>(k16_abs) * n + tile * 64;
      dst_w[2 * t] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
      dst_w[2 * t + 1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
    }
    __syncthreads();
  }
}

template <int W, int ST, int TB, int GS_K32, typename InT, typename OutT>
__global__ void __launch_bounds__(W * 32) sm8_int8_lmhead_gemm_kernel(
    const InT* __restrict__ x, int64_t lda, int m,
    const uint4* __restrict__ w, const uint4* __restrict__ s, int k, int n,
    OutT* __restrict__ out, int64_t ldo) {
  constexpr bool kIsFp16 = std::is_same_v<InT, half>;
  constexpr int TOK = TB * 8;
  constexpr int SW = 128 + 32 * TB;
  constexpr int OFF_X = 128;

  extern __shared__ __align__(128) uint4 smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c4 = lane & 3;
  const int tile = static_cast<int>(blockIdx.x);
  const int row0 = static_cast<int>(blockIdx.y) * TOK;
  x += static_cast<int64_t>(row0) * lda;
  out += static_cast<int64_t>(row0) * ldo;
  m = min(TOK, m - row0);

  const int n_groups = (GS_K32 > 0) ? (k / (32 * GS_K32)) : (k / 32);
  const int g0 = (warp * n_groups) / W;
  const int g1 = ((warp + 1) * n_groups) / W;
  const int units_per_grp = (GS_K32 > 0) ? GS_K32 : 1;
  const int u0 = g0 * units_per_grp;
  const int u1 = g1 * units_per_grp;
  int l_left = u1 - u0;

  uint4* const wring = smem + warp * ST * SW;
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));

  const int q0 = lane;
  const int q1 = 32 + lane;
  const uint32_t d_w0 = static_cast<uint32_t>((q0 ^ ((q0 >> 3) & 1)) * 16);
  const uint32_t d_w1 = static_cast<uint32_t>((q1 ^ ((q1 >> 3) & 1)) * 16);
  const uint32_t d_x =
      static_cast<uint32_t>((OFF_X + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16);
  const int sw = (lane >> 2) & 1;
  const int r_w0 = (2 * lane) ^ sw;
  const int r_w1 = (2 * lane + 1) ^ sw;
  const uint32_t r_x = static_cast<uint32_t>(
      (OFF_X + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16);

  const int64_t row_n = n;
  const uint4* l_pw = w + static_cast<int64_t>(u0) * 2 * row_n + tile * 64 + lane;
  int xb_n[TB];
  const InT* l_px[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) {
    const int row = b * 8 + g;
    xb_n[b] = (row < m) ? 16 : 0;
    l_px[b] = x + static_cast<int64_t>(row < m ? row : 0) * lda + u0 * 32 + c4 * 8;
  }

  auto issue = [&](const int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + static_cast<uint32_t>(slot * SW * 16);
      sm8_cp16(dst + d_w0, l_pw);
      sm8_cp16(dst + d_w1, l_pw + 32);
      sm8_cp16(dst + 1024 + d_w0, l_pw + row_n);
      sm8_cp16(dst + 1024 + d_w1, l_pw + row_n + 32);
#pragma unroll
      for (int b = 0; b < TB; ++b) {
        sm8_cp16z(dst + d_x + static_cast<uint32_t>(b * 512), l_px[b], xb_n[b]);
        l_px[b] += 32;
      }
      --l_left;
      l_pw += 2 * row_n;
    }
    sm8_cp_commit();
  };

#pragma unroll
  for (int st = 0; st < ST - 1; ++st) issue(st);

  float acc[TB][4][4];
#pragma unroll
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[bb][j][v] = 0.0f;

  auto load_scale_pair = [&](const uint4& sv, int jj) -> float2 {
    if constexpr (kIsFp16) {
      const half2* s2 = reinterpret_cast<const half2*>(&sv);
      return __half22float2(s2[jj]);
    } else {
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
      return __bfloat1622float2(s2[jj]);
    }
  };

  auto mma_unit = [&](float (&dst_acc)[TB][4][4], uint32_t qa, uint32_t qb,
                      int jj, const uint32_t (&xb)[TB][4], int i) {
    uint32_t a0, a1, a2, a3;
    if constexpr (kIsFp16) {
      a0 = sm8_lo_to_fp162(qa);
      a2 = sm8_hi_to_fp162(qa);
      a1 = sm8_lo_to_fp162(qb);
      a3 = sm8_hi_to_fp162(qb);
#pragma unroll
      for (int bb = 0; bb < TB; ++bb) {
        sm8_mma_fp16(dst_acc[bb][jj], a0, a1, a2, a3, xb[bb][2 * i],
                     xb[bb][2 * i + 1]);
      }
    } else {
      a0 = sm8_lo_to_bf162(qa);
      a2 = sm8_hi_to_bf162(qa);
      a1 = sm8_lo_to_bf162(qb);
      a3 = sm8_hi_to_bf162(qb);
#pragma unroll
      for (int bb = 0; bb < TB; ++bb) {
        sm8_mma_bf16(dst_acc[bb][jj], a0, a1, a2, a3, xb[bb][2 * i],
                     xb[bb][2 * i + 1]);
      }
    }
  };

  if constexpr (GS_K32 == 0) {
    int rem = u1 - u0;
    while (rem > 0) {
#pragma unroll
      for (int st = 0; st < ST; ++st) {
        if (rem > 0) {
          sm8_cp_wait<ST - 2>();
          __syncwarp();
          issue((st + ST - 1) % ST);
          const uint4* stp = wring + st * SW;
          const uint32_t st_b = ring + static_cast<uint32_t>(st * SW * 16);
          uint32_t xb[TB][4];
#pragma unroll
          for (int bb = 0; bb < TB; ++bb)
            sm8_ldsm4(st_b + r_x + static_cast<uint32_t>(bb * 512), xb[bb]);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const uint4 wv0 = stp[i * 64 + r_w0];
            const uint4 wv1 = stp[i * 64 + r_w1];
            const uint32_t wd[8] = {wv0.x, wv0.y, wv0.z, wv0.w,
                                    wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              mma_unit(acc, wd[2 * jj], wd[2 * jj + 1], jj, xb, i);
            }
          }
          --rem;
        }
      }
    }
    sm8_cp_wait<0>();
    const uint4 sv = __ldg(s + tile * 8 + g);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const float2 sf = load_scale_pair(sv, jj);
#pragma unroll
      for (int bb = 0; bb < TB; ++bb) {
        acc[bb][jj][0] *= sf.x;
        acc[bb][jj][1] *= sf.x;
        acc[bb][jj][2] *= sf.y;
        acc[bb][jj][3] *= sf.y;
      }
    }
  } else {
    int st_idx = 0;
    for (int grp = g0; grp < g1; ++grp) {
      float tmp[TB][4][4];
#pragma unroll
      for (int bb = 0; bb < TB; ++bb)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int v = 0; v < 4; ++v) tmp[bb][j][v] = 0.0f;
#pragma unroll
      for (int u = 0; u < GS_K32; ++u) {
        const int st = st_idx;
        st_idx = (st_idx + 1 == ST) ? 0 : (st_idx + 1);
        sm8_cp_wait<ST - 2>();
        __syncwarp();
        issue((st + ST - 1) % ST);
        const uint4* stp = wring + st * SW;
        const uint32_t st_b = ring + static_cast<uint32_t>(st * SW * 16);
        uint32_t xb[TB][4];
#pragma unroll
        for (int bb = 0; bb < TB; ++bb)
          sm8_ldsm4(st_b + r_x + static_cast<uint32_t>(bb * 512), xb[bb]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint4 wv0 = stp[i * 64 + r_w0];
          const uint4 wv1 = stp[i * 64 + r_w1];
          const uint32_t wd[8] = {wv0.x, wv0.y, wv0.z, wv0.w,
                                  wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            mma_unit(tmp, wd[2 * jj], wd[2 * jj + 1], jj, xb, i);
          }
        }
      }
      const uint4 sv =
          __ldg(s + static_cast<int64_t>(grp) * (n >> 3) + tile * 8 + g);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float2 sf = load_scale_pair(sv, jj);
#pragma unroll
        for (int bb = 0; bb < TB; ++bb) {
          acc[bb][jj][0] = fmaf(tmp[bb][jj][0], sf.x, acc[bb][jj][0]);
          acc[bb][jj][1] = fmaf(tmp[bb][jj][1], sf.x, acc[bb][jj][1]);
          acc[bb][jj][2] = fmaf(tmp[bb][jj][2], sf.y, acc[bb][jj][2]);
          acc[bb][jj][3] = fmaf(tmp[bb][jj][3], sf.y, acc[bb][jj][3]);
        }
      }
    }
    sm8_cp_wait<0>();
  }

  __syncthreads();
  float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 68;
#pragma unroll
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int col = 16 * jj + 8 * (v >> 1) + g;
        const int tok = bb * 8 + 2 * c4 + (v & 1);
        tw[tok * 68 + col] = acc[bb][jj][v];
      }
  __syncthreads();

  float* base = reinterpret_cast<float*>(smem);
  OutT* out_t = out + tile * 64;
  for (int row = warp; row < m; row += W) {
    float2 sum = *reinterpret_cast<const float2*>(base + row * 68 + 2 * lane);
#pragma unroll
    for (int w_i = 1; w_i < W; ++w_i) {
      const float2 v = *reinterpret_cast<const float2*>(
          base + (w_i * TOK + row) * 68 + 2 * lane);
      sum.x += v.x;
      sum.y += v.y;
    }
    if constexpr (std::is_same_v<OutT, float>) {
      *reinterpret_cast<float2*>(out_t + static_cast<int64_t>(row) * ldo +
                                 2 * lane) = sum;
    } else if constexpr (std::is_same_v<OutT, half>) {
      *reinterpret_cast<half2*>(out_t + static_cast<int64_t>(row) * ldo +
                                2 * lane) = __floats2half2_rn(sum.x, sum.y);
    } else {
      *reinterpret_cast<__nv_bfloat162*>(
          out_t + static_cast<int64_t>(row) * ldo + 2 * lane) =
          __floats2bfloat162_rn(sum.x, sum.y);
    }
  }
}

template <int W, int ST, int TB, int GS_K32, typename InT, typename OutT>
OnecatStatus launch_sm8_lmhead_typed(const OnecatGemmSm8LmHeadDesc* desc,
                                     int dev, cudaStream_t cu_stream) {
  constexpr int TOK = TB * 8;
  constexpr int K_ALIGN = (GS_K32 > 0) ? (32 * GS_K32) : 32;
  if (desc->k < K_ALIGN || (desc->k % K_ALIGN) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_sm8_lm_head: k (%d) must be a multiple of %d", desc->k,
        K_ALIGN);
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t lda =
      (desc->input_row_stride > 0) ? desc->input_row_stride : desc->k;
  const int64_t ldo =
      (desc->output_row_stride > 0) ? desc->output_row_stride : desc->n;
  if ((lda & 7) != 0 || (ldo & 1) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_sm8_lm_head: lda (%lld) must be %% 8 == 0 and ldo (%lld) "
        "must be even",
        static_cast<long long>(lda), static_cast<long long>(ldo));
    return ONECAT_ERR_INVALID_ARG;
  }

  constexpr int SW = 128 + 32 * TB;
  constexpr int SM1 = W * ST * SW * 16;
  constexpr int SM2 = W * TOK * 68 * 4;
  constexpr int SMEM = (SM1 > SM2) ? SM1 : SM2;
  auto kern = sm8_int8_lmhead_gemm_kernel<W, ST, TB, GS_K32, InT, OutT>;
  if constexpr (SMEM > 48 * 1024) {
    static std::atomic<uint32_t> smem_mask{0u};
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if (bit == 0u || (smem_mask.load(std::memory_order_relaxed) & bit) == 0u) {
      ONECAT_CUDA_CHECK(cudaFuncSetAttribute(
          kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
      if (bit != 0u) smem_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  const int gy = (desc->m + TOK - 1) / TOK;
  kern<<<dim3(static_cast<unsigned int>(desc->n / 64),
              static_cast<unsigned int>(gy), 1u),
         W * 32, SMEM, cu_stream>>>(
      static_cast<const InT*>(desc->input), lda, desc->m,
      static_cast<const uint4*>(desc->weight_packed),
      static_cast<const uint4*>(desc->scales_packed), desc->k, desc->n,
      static_cast<OutT*>(desc->output), ldo);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_gemm_sm8_lm_head");
}

template <int W, int ST, int TB, int GS_K32>
OnecatStatus launch_sm8_lmhead(const OnecatGemmSm8LmHeadDesc* desc, int dev,
                               cudaStream_t cu_stream) {
  if (desc->is_fp16) {
    if (desc->out_fp32) {
      return launch_sm8_lmhead_typed<W, ST, TB, GS_K32, half, float>(
          desc, dev, cu_stream);
    }
    return launch_sm8_lmhead_typed<W, ST, TB, GS_K32, half, half>(
        desc, dev, cu_stream);
  }
  if (desc->out_fp32) {
    return launch_sm8_lmhead_typed<W, ST, TB, GS_K32, __nv_bfloat16, float>(
        desc, dev, cu_stream);
  }
  return launch_sm8_lmhead_typed<W, ST, TB, GS_K32, __nv_bfloat16,
                                 __nv_bfloat16>(desc, dev, cu_stream);
}

int resolve_sm8_cfg(int group_size, int m, int explicit_cfg) {
  if (explicit_cfg >= 0) return explicit_cfg;
  if (group_size == 128) return (m <= 8) ? 1 : ((m <= 16) ? 3 : 6);
  if (group_size == 32) return (m <= 8) ? 21 : ((m <= 16) ? 22 : 26);
  if (group_size == 0) return (m <= 8) ? 11 : ((m <= 16) ? 13 : 16);
  return -1;
}

}  // namespace

extern "C" {

OnecatStatus onecat_gemm_sm8_pack_weights(const uint8_t* q_sm8,
                                          const void* scales_bf16,
                                          void* out_weight_packed,
                                          void* out_scales_packed, int32_t n,
                                          int32_t k, int32_t num_groups,
                                          OnecatStream stream) {
  if (!q_sm8 || !scales_bf16 || !out_weight_packed || !out_scales_packed ||
      n < 64 || (n & 63) != 0 || k < 32 || (k & 31) != 0 || num_groups < 1) {
    onecat::detail::set_last_error("onecat_gemm_sm8_pack_weights: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  sm8_pack_int8_weights_kernel<<<dim3(static_cast<unsigned int>(k / 16),
                                      static_cast<unsigned int>(n / 64), 1u),
                                 32, 0, cu_stream>>>(
      q_sm8, static_cast<uint4*>(out_weight_packed), n, k);
  sm8_pack_bf16_scales_kernel<<<dim3(static_cast<unsigned int>(num_groups),
                                     static_cast<unsigned int>(n / 64), 1u),
                                32, 0, cu_stream>>>(
      static_cast<const __nv_bfloat16*>(scales_bf16),
      static_cast<uint4*>(out_scales_packed), n, num_groups);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_gemm_sm8_pack_weights");
}

OnecatStatus onecat_gemm_sm8_quant_pack_fp16(const void* weight_fp16,
                                             void* out_weight_packed,
                                             void* out_scales_packed, int32_t n,
                                             int32_t k, int32_t group_size,
                                             OnecatStream stream) {
  const int32_t gs = (group_size == 0) ? k : group_size;
  if (!weight_fp16 || !out_weight_packed || !out_scales_packed || n < 64 ||
      (n & 63) != 0 || k < 32 || (k & 31) != 0 ||
      (group_size != 0 && group_size != 32 && group_size != 128) ||
      (k % gs) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_sm8_quant_pack_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((reinterpret_cast<uintptr_t>(weight_fp16) & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_gemm_sm8_quant_pack_fp16: weight_fp16 must be 16B aligned");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t num_groups = k / gs;
  sm8_quant_pack_fp16_kernel<<<dim3(static_cast<unsigned int>(num_groups),
                                    static_cast<unsigned int>(n / 64), 1u),
                               64, 0, cu_stream>>>(
      static_cast<const half*>(weight_fp16),
      static_cast<uint4*>(out_weight_packed),
      static_cast<uint4*>(out_scales_packed), n, k, gs);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_gemm_sm8_quant_pack_fp16");
}

OnecatStatus onecat_gemm_sm8_lm_head(OnecatSession sess,
                                     const OnecatGemmSm8LmHeadDesc* desc,
                                     OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_gemm_sm8_lm_head: desc is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error("onecat_gemm_sm8_lm_head: negative dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  if (!desc->input || !desc->weight_packed || !desc->scales_packed ||
      !desc->output || desc->n < 64 || (desc->n & 63) != 0) {
    onecat::detail::set_last_error("onecat_gemm_sm8_lm_head: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((reinterpret_cast<uintptr_t>(desc->input) & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_gemm_sm8_lm_head: input must be 16-byte aligned");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int cfg = resolve_sm8_cfg(desc->group_size, desc->m, desc->cfg);
  switch (cfg) {
    case 0:  return launch_sm8_lmhead<4, 3, 1, 4>(desc, dev, cu_stream);
    case 1:  return launch_sm8_lmhead<8, 3, 1, 4>(desc, dev, cu_stream);
    case 3:  return launch_sm8_lmhead<8, 3, 2, 4>(desc, dev, cu_stream);
    case 4:  return launch_sm8_lmhead<4, 3, 2, 4>(desc, dev, cu_stream);
    case 6:  return launch_sm8_lmhead<4, 3, 4, 4>(desc, dev, cu_stream);
    case 10: return launch_sm8_lmhead<4, 3, 1, 0>(desc, dev, cu_stream);
    case 11: return launch_sm8_lmhead<8, 3, 1, 0>(desc, dev, cu_stream);
    case 13: return launch_sm8_lmhead<8, 3, 2, 0>(desc, dev, cu_stream);
    case 16: return launch_sm8_lmhead<4, 3, 4, 0>(desc, dev, cu_stream);
    case 21: return launch_sm8_lmhead<8, 3, 1, 1>(desc, dev, cu_stream);
    case 22: return launch_sm8_lmhead<8, 3, 2, 1>(desc, dev, cu_stream);
    case 26: return launch_sm8_lmhead<4, 3, 4, 1>(desc, dev, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_gemm_sm8_lm_head: unsupported cfg=%d (group_size=%d)", cfg,
          desc->group_size);
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // extern "C"
