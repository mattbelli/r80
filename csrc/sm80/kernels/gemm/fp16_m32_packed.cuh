// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SM70 Exact-FP16 M32/M48/M64 Single-Pass Packed HMMA884
// GEMM (17 <= M <= 64). Reads the EXACT SAME M8-packed weights
// [N/Tile, K/16, Tile, 16] ONCE per CTA across 4/6/8 x 8-row A-groups:
//   - Eliminates 2x weight HBM re-reads at M=17..32 (C=8: -2.8..3.3ms!)
//   - Eliminates unfused cuBLASLt fallback at M=33..64 (C=12/C=16 keep fused
//     wqkv_gate, wqkv_idx, down_gate_shared, shared_up & Clamped-ReLU^2!)
//   - Reuses a single partials[Split][16 * Tile] SMEM buffer in 16-row phases
//     (<= 32 KiB SMEM for every (Warps, Tile)), 0-ULP bit-exact to M8/M16,
//     regs <= 128, lmem == 0B.
#pragma once

#include "fp16_m16_packed.cuh"

namespace onecat::sm70::fp16_detail {

template <int Warps, int Tile, int RowGroups, bool kSplitOut, bool kExtraEpi>
__global__ __launch_bounds__(Warps * 32,
                             (RowGroups == 4 && Warps <= 8) ? 2 : 1)
void fp16_m_wide_packed_kernel(
    void* __restrict__ output_raw,
    onecat::sm70::fp8_detail::SplitOutPod split_pod,
    const half* __restrict__ input, const half* __restrict__ input1,
    const half* __restrict__ weight, int m, int n, int k, int k0, int k1,
    int a_row_stride, int a1_row_stride, float alpha, float beta,
    float clamp_limit, int out_fp32) {
  static_assert(RowGroups == 4 || RowGroups == 6 || RowGroups == 8);
  constexpr int Split = Warps;
  constexpr int kPhases = RowGroups / 2;
  __shared__ float partials[Split][16 * Tile];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int g_lane = lane >> 2;
  const int t_lane = lane & 3;
  const int split = warp;
  const int groups = k >> 4;
  const int count = groups / Split;
  const int begin = split * count;

  const bool k_concat_a = (!kSplitOut) && kExtraEpi && (input1 != nullptr);
  const bool n_split_a = kSplitOut && kExtraEpi && (input1 != nullptr) &&
                         (static_cast<int>(blockIdx.x) * Tile >= k0);
  const half* my_x_base = n_split_a ? input1 : input;
  const int lda0 = n_split_a
                       ? ((a1_row_stride > 0) ? a1_row_stride : k)
                       : ((a_row_stride > 0) ? a_row_stride
                                             : (k_concat_a ? k0 : k));
  const int lda1 = (a1_row_stride > 0) ? a1_row_stride : k1;
  const int g0 = k0 >> 4;
  const int g01 = (k0 + k1) >> 4;

  const size_t w_step = static_cast<size_t>(Tile) * 16u;

  auto load_a_pair32 = [&](int r, int g, uint32_t& a_lo, uint32_t& a_hi) {
    if (r >= m) {
      a_lo = 0u;
      a_hi = 0u;
      return;
    }
    const half* p = nullptr;
    if constexpr (!kSplitOut && kExtraEpi) {
      if (k_concat_a) {
        if (g < g0) {
          p = my_x_base + static_cast<size_t>(r) * lda0 + g * 16;
        } else if (g < g01) {
          p = input1 + static_cast<size_t>(r) * lda1 + (g - g0) * 16;
        }
      } else {
        p = my_x_base + static_cast<size_t>(r) * lda0 + g * 16;
      }
    } else {
      p = my_x_base + static_cast<size_t>(r) * lda0 + g * 16;
    }
    if (p != nullptr) {
      a_lo = __ldg(reinterpret_cast<const uint32_t*>(p + t_lane * 2));
      a_hi = __ldg(reinterpret_cast<const uint32_t*>(p + 8 + t_lane * 2));
    } else {
      a_lo = 0u;
      a_hi = 0u;
    }
  };

  constexpr int kAccCols = (Tile == 32) ? 8 : 4;
  constexpr int kAccRows = (Tile == 8) ? kPhases : RowGroups;
  float acc[kAccRows][kAccCols];
#pragma unroll
  for (int rg = 0; rg < kAccRows; ++rg) {
#pragma unroll
    for (int i = 0; i < kAccCols; ++i) acc[rg][i] = 0.0f;
  }

  if constexpr (Tile == 32) {
    const int slot = ::onecat::sm80::qpn_lane_for_m16n8k16(lane);
    const half* w_ptr =
        weight +
        ((static_cast<size_t>(blockIdx.x) * groups + begin) * 32u + slot) * 16u;
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
      const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(w_ptr));
      const uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(w_ptr + 8));
      w_ptr += w_step;
      const int g_k = begin + i;
      uint32_t u0 = w0.x, u1 = w0.y, u2 = w0.z, u3 = w0.w;
      uint32_t u4 = w1.x, u5 = w1.y, u6 = w1.z, u7 = w1.w;
      ::onecat::sm80::transpose_4x4_u32(u0, u1, u2, u3, lane);
      ::onecat::sm80::transpose_4x4_u32(u4, u5, u6, u7, lane);
#pragma unroll
      for (int rg = 0; rg < RowGroups; ++rg) {
        uint32_t a_lo, a_hi;
        load_a_pair32(rg * 8 + g_lane, g_k, a_lo, a_hi);
        ::onecat::sm80::mma_m16n8k16_f16_f32(
            acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3], u0, u1, u4, u5,
            a_lo, a_hi, acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3]);
        ::onecat::sm80::mma_m16n8k16_f16_f32(
            acc[rg][4], acc[rg][5], acc[rg][6], acc[rg][7], u2, u3, u6, u7,
            a_lo, a_hi, acc[rg][4], acc[rg][5], acc[rg][6], acc[rg][7]);
      }
    }
  } else if constexpr (Tile == 16) {
    const int slot_lo = m16_col_to_slot16(g_lane);
    const int slot_hi = m16_col_to_slot16(g_lane + 8);
    const size_t base_off =
        (static_cast<size_t>(blockIdx.x) * groups + begin) * 16u;
    const half* w_lo = weight + (base_off + slot_lo) * 16u + t_lane * 2;
    const half* w_hi = weight + (base_off + slot_hi) * 16u + t_lane * 2;
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
      const uint32_t b0 = __ldcs(reinterpret_cast<const uint32_t*>(w_lo));
      const uint32_t b2 = __ldcs(reinterpret_cast<const uint32_t*>(w_lo + 8));
      const uint32_t b1 = __ldcs(reinterpret_cast<const uint32_t*>(w_hi));
      const uint32_t b3 = __ldcs(reinterpret_cast<const uint32_t*>(w_hi + 8));
      w_lo += w_step;
      w_hi += w_step;
      const int g_k = begin + i;
#pragma unroll
      for (int rg = 0; rg < RowGroups; ++rg) {
        uint32_t a_lo, a_hi;
        load_a_pair32(rg * 8 + g_lane, g_k, a_lo, a_hi);
        ::onecat::sm80::mma_m16n8k16_f16_f32(
            acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3], b0, b1, b2, b3,
            a_lo, a_hi, acc[rg][0], acc[rg][1], acc[rg][2], acc[rg][3]);
      }
    }
  } else {
    const half* w_ptr =
        weight +
        ((static_cast<size_t>(blockIdx.x) * groups + begin) * 8u + g_lane) *
            16u +
        t_lane * 2;
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
      const uint32_t b0 = __ldcs(reinterpret_cast<const uint32_t*>(w_ptr));
      const uint32_t b1 = __ldcs(reinterpret_cast<const uint32_t*>(w_ptr + 8));
      w_ptr += w_step;
      const int g_k = begin + i;
#pragma unroll
      for (int ph = 0; ph < kPhases; ++ph) {
        uint32_t a0, a2, a1, a3;
        load_a_pair32(ph * 16 + g_lane, g_k, a0, a2);
        load_a_pair32(ph * 16 + 8 + g_lane, g_k, a1, a3);
        ::onecat::sm80::mma_m16n8k16_f16_f32(
            acc[ph][0], acc[ph][1], acc[ph][2], acc[ph][3], a0, a1, a2, a3, b0,
            b1, acc[ph][0], acc[ph][1], acc[ph][2], acc[ph][3]);
      }
    }
  }

#pragma unroll
  for (int ph = 0; ph < kPhases; ++ph) {
    const int m_base = ph * 16;
    const int m_local = min(16, m - m_base);
    if (m_local <= 0) break;
    const bool has_g1 = (m_local > 8);

    if constexpr (Tile == 32) {
      const int r0 = t_lane * 2;
      const int r1 = r0 + 1;
      partials[split][r0 * 32 + g_lane] = acc[ph * 2][0];
      partials[split][r1 * 32 + g_lane] = acc[ph * 2][1];
      partials[split][r0 * 32 + g_lane + 8] = acc[ph * 2][2];
      partials[split][r1 * 32 + g_lane + 8] = acc[ph * 2][3];
      partials[split][r0 * 32 + g_lane + 16] = acc[ph * 2][4];
      partials[split][r1 * 32 + g_lane + 16] = acc[ph * 2][5];
      partials[split][r0 * 32 + g_lane + 24] = acc[ph * 2][6];
      partials[split][r1 * 32 + g_lane + 24] = acc[ph * 2][7];
      if (has_g1) {
        partials[split][(r0 + 8) * 32 + g_lane] = acc[ph * 2 + 1][0];
        partials[split][(r1 + 8) * 32 + g_lane] = acc[ph * 2 + 1][1];
        partials[split][(r0 + 8) * 32 + g_lane + 8] = acc[ph * 2 + 1][2];
        partials[split][(r1 + 8) * 32 + g_lane + 8] = acc[ph * 2 + 1][3];
        partials[split][(r0 + 8) * 32 + g_lane + 16] = acc[ph * 2 + 1][4];
        partials[split][(r1 + 8) * 32 + g_lane + 16] = acc[ph * 2 + 1][5];
        partials[split][(r0 + 8) * 32 + g_lane + 24] = acc[ph * 2 + 1][6];
        partials[split][(r1 + 8) * 32 + g_lane + 24] = acc[ph * 2 + 1][7];
      }
    } else if constexpr (Tile == 16) {
      const int r0 = t_lane * 2;
      const int r1 = r0 + 1;
      partials[split][r0 * 16 + g_lane] = acc[ph * 2][0];
      partials[split][r1 * 16 + g_lane] = acc[ph * 2][1];
      partials[split][r0 * 16 + g_lane + 8] = acc[ph * 2][2];
      partials[split][r1 * 16 + g_lane + 8] = acc[ph * 2][3];
      if (has_g1) {
        partials[split][(r0 + 8) * 16 + g_lane] = acc[ph * 2 + 1][0];
        partials[split][(r1 + 8) * 16 + g_lane] = acc[ph * 2 + 1][1];
        partials[split][(r0 + 8) * 16 + g_lane + 8] = acc[ph * 2 + 1][2];
        partials[split][(r1 + 8) * 16 + g_lane + 8] = acc[ph * 2 + 1][3];
      }
    } else {
      partials[split][g_lane * 8 + t_lane * 2] = acc[ph][0];
      partials[split][g_lane * 8 + t_lane * 2 + 1] = acc[ph][1];
      if (has_g1) {
        partials[split][(g_lane + 8) * 8 + t_lane * 2] = acc[ph][2];
        partials[split][(g_lane + 8) * 8 + t_lane * 2 + 1] = acc[ph][3];
      }
    }
    __syncthreads();

    for (int element = static_cast<int>(threadIdx.x); element < m_local * Tile;
         element += static_cast<int>(blockDim.x)) {
      float value = 0.0f;
#pragma unroll
      for (int part = 0; part < Split; ++part) {
        value += partials[part][element];
      }
      value *= alpha;
      const int out_row = element / Tile;
      const int global_row = m_base + out_row;
      const int out_col = element - out_row * Tile;
      const int gcol = static_cast<int>(blockIdx.x) * Tile + out_col;
      if constexpr (kSplitOut) {
        void* dst = nullptr;
        int ld = 0;
        int lcol = 0;
        int s_idx = 0;
        if (gcol < split_pod.e0) {
          dst = split_pod.o0; ld = split_pod.n0; lcol = gcol; s_idx = 0;
        } else if (gcol < split_pod.e1) {
          dst = split_pod.o1; ld = split_pod.n1; lcol = gcol - split_pod.e0; s_idx = 1;
        } else if (gcol < split_pod.e2) {
          dst = split_pod.o2; ld = split_pod.n2; lcol = gcol - split_pod.e1; s_idx = 2;
        } else if (gcol < split_pod.e3) {
          dst = split_pod.o3; ld = split_pod.n3; lcol = gcol - split_pod.e2; s_idx = 3;
        } else if (gcol < split_pod.e4) {
          dst = split_pod.o4; ld = split_pod.n4; lcol = gcol - split_pod.e3; s_idx = 4;
        }
        if (dst != nullptr) {
          const size_t off = static_cast<size_t>(global_row) * ld + lcol;
          if ((out_fp32 & (1 << s_idx)) != 0) {
            static_cast<float*>(dst)[off] = value;
          } else {
            if constexpr (kExtraEpi) {
              if (clamp_limit != 0.0f && (k0 == 0 || gcol >= k0)) {
                value = m8_clamped_relu2(value, clamp_limit);
              }
            }
            static_cast<half*>(dst)[off] = __float2half_rn(value);
          }
        }
      } else {
        const size_t off = static_cast<size_t>(global_row) * n + gcol;
        if constexpr (kExtraEpi) {
          if (out_fp32 != 0) {
            static_cast<float*>(output_raw)[off] = value;
          } else {
            if (clamp_limit != 0.0f) {
              value = m8_clamped_relu2(value, clamp_limit);
            }
            auto* out_h = static_cast<half*>(output_raw);
            if (beta != 0.0f) {
              value += beta * __half2float(out_h[off]);
            }
            out_h[off] = __float2half_rn(value);
          }
        } else {
          static_cast<half*>(output_raw)[off] = __float2half_rn(value);
        }
      }
    }
    if (ph + 1 < kPhases) {
      __syncthreads();
    }
  }
}

template <int RowGroups>
inline OnecatStatus launch_fp16_m_wide_packed_rg(
    void* c, const half* ah, const half* a1h, const half* wh, int m, int n,
    int k, int k0, int k1, int tile, int warps, int a_row_stride,
    int a1_row_stride, float alpha, float beta, float clamp_limit, int out_fp32,
    bool extra, cudaStream_t cu_stream) {
  onecat::sm70::fp8_detail::SplitOutPod dummy{};
#define LAUNCH_MW(W, T, E)                                                     \
  fp16_m_wide_packed_kernel<W, T, RowGroups, false, E>                         \
      <<<static_cast<unsigned int>(n / T), W * 32, 0, cu_stream>>>(            \
          c, dummy, ah, a1h, wh, m, n, k, k0, k1, a_row_stride, a1_row_stride, \
          alpha, beta, clamp_limit, out_fp32)
#define DISPATCH_MW(E)                                                         \
  do {                                                                         \
    if (warps == 4) { LAUNCH_MW(4, 32, E); }                                   \
    else if (tile == 8 && warps == 8) { LAUNCH_MW(8, 8, E); }                  \
    else if (tile == 8 && warps == 16) { LAUNCH_MW(16, 8, E); }                \
    else if (tile == 16 && warps == 8) { LAUNCH_MW(8, 16, E); }                \
    else if (tile == 16 && warps == 16) { LAUNCH_MW(16, 16, E); }              \
    else if (tile == 32 && warps == 8) { LAUNCH_MW(8, 32, E); }                \
    else { LAUNCH_MW(16, 32, E); }                                             \
  } while (0)
  if (!extra) { DISPATCH_MW(false); } else { DISPATCH_MW(true); }
#undef DISPATCH_MW
#undef LAUNCH_MW
  return onecat::sm70::check_kernel_launch("fp16_m_wide_packed_kernel");
}

inline OnecatStatus launch_fp16_m32_to_m64_packed(
    void* c, const half* ah, const half* a1h, const half* wh, int m, int n,
    int k, int k0, int k1, int tile, int warps, int a_row_stride,
    int a1_row_stride, float alpha, float beta, float clamp_limit, int out_fp32,
    bool extra, cudaStream_t cu_stream) {
  if (m <= 32) {
    return launch_fp16_m_wide_packed_rg<4>(
        c, ah, a1h, wh, m, n, k, k0, k1, tile, warps, a_row_stride,
        a1_row_stride, alpha, beta, clamp_limit, out_fp32, extra, cu_stream);
  }
  if (m <= 48) {
    return launch_fp16_m_wide_packed_rg<6>(
        c, ah, a1h, wh, m, n, k, k0, k1, tile, warps, a_row_stride,
        a1_row_stride, alpha, beta, clamp_limit, out_fp32, extra, cu_stream);
  }
  return launch_fp16_m_wide_packed_rg<8>(
      c, ah, a1h, wh, m, n, k, k0, k1, tile, warps, a_row_stride, a1_row_stride,
      alpha, beta, clamp_limit, out_fp32, extra, cu_stream);
}

template <int RowGroups>
inline OnecatStatus launch_fp16_m_wide_packed_split_rg(
    onecat::sm70::fp8_detail::SplitOutPod pod, const half* ah, const half* a1h,
    const half* wh, int m, int total_n, int k, int k0, int tile, int warps,
    int a_row_stride, int a1_row_stride, float alpha, float clamp_limit,
    int out_fp32, bool extra, cudaStream_t cu_stream) {
#define LAUNCH_MW_S(W, T, E)                                                   \
  fp16_m_wide_packed_kernel<W, T, RowGroups, true, E>                          \
      <<<static_cast<unsigned int>(total_n / T), W * 32, 0, cu_stream>>>(      \
          nullptr, pod, ah, a1h, wh, m, total_n, k, k0, 0, a_row_stride,       \
          a1_row_stride, alpha, 0.0f, clamp_limit, out_fp32)
#define DISPATCH_MW_S(E)                                                       \
  do {                                                                         \
    if (tile == 8 && warps == 8) { LAUNCH_MW_S(8, 8, E); }                     \
    else if (tile == 8 && warps == 16) { LAUNCH_MW_S(16, 8, E); }              \
    else if (tile == 16 && warps == 8) { LAUNCH_MW_S(8, 16, E); }              \
    else if (tile == 16 && warps == 16) { LAUNCH_MW_S(16, 16, E); }            \
    else if (tile == 32 && warps == 8) { LAUNCH_MW_S(8, 32, E); }              \
    else { LAUNCH_MW_S(16, 32, E); }                                           \
  } while (0)
  if (!extra) { DISPATCH_MW_S(false); } else { DISPATCH_MW_S(true); }
#undef DISPATCH_MW_S
#undef LAUNCH_MW_S
  return onecat::sm70::check_kernel_launch("fp16_m_wide_packed_split_kernel");
}

inline OnecatStatus launch_fp16_m32_to_m64_packed_split(
    onecat::sm70::fp8_detail::SplitOutPod pod, const half* ah, const half* a1h,
    const half* wh, int m, int total_n, int k, int k0, int tile, int warps,
    int a_row_stride, int a1_row_stride, float alpha, float clamp_limit,
    int out_fp32, bool extra, cudaStream_t cu_stream) {
  if (m <= 32) {
    return launch_fp16_m_wide_packed_split_rg<4>(
        pod, ah, a1h, wh, m, total_n, k, k0, tile, warps, a_row_stride,
        a1_row_stride, alpha, clamp_limit, out_fp32, extra, cu_stream);
  }
  if (m <= 48) {
    return launch_fp16_m_wide_packed_split_rg<6>(
        pod, ah, a1h, wh, m, total_n, k, k0, tile, warps, a_row_stride,
        a1_row_stride, alpha, clamp_limit, out_fp32, extra, cu_stream);
  }
  return launch_fp16_m_wide_packed_split_rg<8>(
      pod, ah, a1h, wh, m, total_n, k, k0, tile, warps, a_row_stride,
      a1_row_stride, alpha, clamp_limit, out_fp32, extra, cu_stream);
}

}  // namespace onecat::sm70::fp16_detail
