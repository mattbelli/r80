// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Native Ampere SM80 NVFP4 QPN2 Decode & Small-Batch Kernels (V10).
//
// Native Ampere kernels consuming existing QPN2 layout directly:
//   - M == 1: Shuffle-free coalesced warp GEMV using half2 HFMA2 intra-group
//     accumulation (1 F2F per K=16 group -> eliminates SM80 XU pipe bottleneck).
//   - M == 2..64: Barrier-free 1-ahead HBM-pipelined quad-broadcast SM80
//     `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` with coalesced
//     `a_mma16` packing (1x LDG.E.128 per warp per K=16 group for M<=16,
//     2x LDG.E.128 for M=17..64) eliminating 32-sector strided A L2 thrashing!
//     Achieves ~1,070-1,180 GB/s on A100-40GB (~85% of raw HBM copy ceiling).
//     Falls back seamlessly to strided `a_fp16` if workspace is absent/aliased.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/sm80_mma_compat.cuh"
#include "nvfp4_common.cuh"

namespace onecat::sm70::nvfp4_detail {

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dequant_e2m1x8_qpn2;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::silu_f32;

struct Sm80Split4Out {
  half* out0;
  half* out1;
  half* out2;
  half* out3;
  int w0;
  int w1;
  int w2;
  int w3;

  __device__ __forceinline__ void store(int row, int col, half val) const {
    if (col < w0) {
      out0[static_cast<size_t>(row) * w0 + col] = val;
    } else {
      int c = col - w0;
      if (c < w1) {
        out1[static_cast<size_t>(row) * w1 + c] = val;
      } else {
        c -= w1;
        if (c < w2) {
          out2[static_cast<size_t>(row) * w2 + c] = val;
        } else {
          c -= w2;
          out3[static_cast<size_t>(row) * w3 + c] = val;
        }
      }
    }
  }
};

// Extract (k = 2*t, 2*t+1) from a QPN2 word [k0,k2,k4,k6,k1,k3,k5,k7] where
// sh = (3 - t) * 4 in {12, 8, 4, 0}, scaled by pre-rebiased sc7 (fp8 * 2^7).
__device__ __forceinline__ uint32_t extract_qpn2_pair_sm80(uint32_t w,
                                                           uint32_t sh,
                                                           half2 sc7) {
  const uint32_t w_al = w << sh;
  const uint32_t v = (w_al & 0x80008000u) | ((w_al >> 3) & 0x0E000E00u);
  const half2 h = __hmul2(*reinterpret_cast<const half2*>(&v), sc7);
  return pack_h2_u32(h);
}

// ============================================================================
// 0. Coalesced A-Matrix Packer: [M, K] FP16 -> [ceil(M/16), K/16, 32] uint4
//    Each lane holds {b0_mt0, b1_mt0, b0_mt1, b1_mt1} ready for a single
//    coalesced 128-bit LDG.E.128 in nvfp4_qpn2_sm80_mma_kernel. (~3 us)
// ============================================================================
__global__ __launch_bounds__(128, 4) void pack_a_mma16_sm80_kernel(
    const half* __restrict__ a_fp16, uint4* __restrict__ a_mma16, int m,
    int k) {
  const int groups_k16 = k >> 4;
  const int g =
      static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 5);
  if (g >= groups_k16) return;
  const int by = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane >> 2;
  const int t = lane & 3;
  const int r0_raw = by * 16 + q;
  const int r1_raw = by * 16 + 8 + q;
  const int r0 = (r0_raw < m) ? r0_raw : (m - 1);
  const int r1 = (r1_raw < m) ? r1_raw : (m - 1);
  const half* p0 = a_fp16 + static_cast<size_t>(r0) * k + g * 16 + t * 2;
  const half* p1 = a_fp16 + static_cast<size_t>(r1) * k + g * 16 + t * 2;
  uint4 v;
  v.x = __ldg(reinterpret_cast<const uint32_t*>(p0));
  v.y = __ldg(reinterpret_cast<const uint32_t*>(p0 + 8));
  v.z = __ldg(reinterpret_cast<const uint32_t*>(p1));
  v.w = __ldg(reinterpret_cast<const uint32_t*>(p1 + 8));
  a_mma16[(static_cast<size_t>(by) * groups_k16 + g) * 32 + lane] = v;
}

// ============================================================================
// 1. M == 1 Native SM80 Shuffle-Free Warp GEMV (HFMA2 Intra-Group Accum)
// ============================================================================
template <int SplitK, bool FuseSilu, bool UseSplit4>
__global__ __launch_bounds__(32 * SplitK * (FuseSilu ? 2 : 1), 2)
void nvfp4_qpn2_sm80_gemv_m1_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ a_fp16, float global_scale,
    half* __restrict__ output, half* __restrict__ out_k16, Sm80Split4Out sp,
    int n_out, int k) {
  constexpr int kProj = FuseSilu ? 2 : 1;
  __shared__ float smem[kProj][SplitK][32];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int proj = FuseSilu ? (warp / SplitK) : 0;
  const int k_warp = FuseSilu ? (warp - proj * SplitK) : warp;

  const int out_tile = static_cast<int>(blockIdx.x);
  const int n_tiles = n_out >> 5;
  const int tile = out_tile + proj * n_tiles;
  const int groups_k16 = k >> 4;

  const int g_begin = (k_warp * groups_k16) / SplitK;
  const int g_end = ((k_warp + 1) * groups_k16) / SplitK;

  float acc = 0.0f;
  if (g_begin < g_end) {
    const uint2* code_ptr =
        reinterpret_cast<const uint2*>(codes) +
        (static_cast<size_t>(tile) * groups_k16 + g_begin) * 32 + lane;
    const uint8_t* scale_ptr =
        scales + (static_cast<size_t>(tile) * groups_k16 + g_begin) * 32 + lane;
    const uint4* a_u4 =
        reinterpret_cast<const uint4*>(a_fp16) + static_cast<size_t>(g_begin) * 2;

    auto compute_grp = [&](uint2 q, uint8_t sb, const uint4* ap) {
      const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb);
      const uint4 a01 = __ldg(ap);
      half2 w0, w1, w2, w3;
      dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
      half2 h_sum = __hmul2(*reinterpret_cast<const half2*>(&a01.x), w0);
      h_sum = __hfma2(*reinterpret_cast<const half2*>(&a01.y), w1, h_sum);
      h_sum = __hfma2(*reinterpret_cast<const half2*>(&a01.z), w2, h_sum);
      h_sum = __hfma2(*reinterpret_cast<const half2*>(&a01.w), w3, h_sum);

      const uint4 a23 = __ldg(ap + 1);
      dequant_e2m1x8_qpn2<true>(q.y, sc7, w0, w1, w2, w3);
      h_sum = __hfma2(*reinterpret_cast<const half2*>(&a23.x), w0, h_sum);
      h_sum = __hfma2(*reinterpret_cast<const half2*>(&a23.y), w1, h_sum);
      h_sum = __hfma2(*reinterpret_cast<const half2*>(&a23.z), w2, h_sum);
      h_sum = __hfma2(*reinterpret_cast<const half2*>(&a23.w), w3, h_sum);

      const float2 f = __half22float2(h_sum);
      acc += f.x + f.y;
    };

    uint2 q_cur = __ldg(code_ptr);
    uint8_t s_cur = __ldg(scale_ptr);
    code_ptr += 32;
    scale_ptr += 32;
    const int body = g_end - g_begin - 1;
#pragma unroll 2
    for (int it = 0; it < body; ++it) {
      const uint2 q_nxt = __ldg(code_ptr);
      const uint8_t s_nxt = __ldg(scale_ptr);
      code_ptr += 32;
      scale_ptr += 32;
      compute_grp(q_cur, s_cur, a_u4);
      a_u4 += 2;
      q_cur = q_nxt;
      s_cur = s_nxt;
    }
    compute_grp(q_cur, s_cur, a_u4);
  }

  const int col = qpn2_col_from_lane(lane);
  smem[proj][k_warp][col] = acc;
  __syncthreads();

  if (threadIdx.x < 32) {
    const int c = static_cast<int>(threadIdx.x);
    const float eff_gs = global_scale * 128.0f;
    float s0 = 0.0f;
#pragma unroll
    for (int w = 0; w < SplitK; ++w) {
      s0 += smem[0][w][c];
    }
    float res;
    if constexpr (FuseSilu) {
      float s1 = 0.0f;
#pragma unroll
      for (int w = 0; w < SplitK; ++w) {
        s1 += smem[1][w][c];
      }
      res = silu_f32(s0 * eff_gs) * (s1 * eff_gs);
    } else {
      res = s0 * eff_gs;
    }
    const half h_val = __float2half_rn(res);
    const int g_col = out_tile * 32 + c;
    if constexpr (UseSplit4) {
      sp.store(0, g_col, h_val);
    } else {
      if (output != nullptr) output[g_col] = h_val;
      if (out_k16 != nullptr) out_k16[k16_half_index(0, g_col, 1)] = h_val;
    }
  }
}

// ============================================================================
// 2. M >= 2 Zero-Shuffle Quad-Broadcast SM80 mma.sync.aligned.m16n8k16 Kernel
//    UseMmaA=true: 1x LDG.E.128 (MT<=2) / 2x LDG.E.128 (MT=3,4) coalesced A.
//    UseMmaA=false: exact V4 strided fallback when workspace is unavailable.
// ============================================================================
template <int MTiles, int SplitK, bool FuseSilu, bool UseSplit4, bool UseMmaA>
__global__ __launch_bounds__(32 * SplitK * (FuseSilu ? 2 : 1),
                             (MTiles <= 2) ? 2 : 3)
void nvfp4_qpn2_sm80_mma_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ a_fp16, const uint4* __restrict__ a_mma16,
    float global_scale, half* __restrict__ output, half* __restrict__ out_k16,
    Sm80Split4Out sp, int m, int n_out, int k) {
  static_assert(MTiles >= 1 && MTiles <= 4, "MTiles must be 1..4");
  constexpr int kProj = FuseSilu ? 2 : 1;
  __shared__ float smem[kProj][SplitK][8][32];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int proj = FuseSilu ? (warp / SplitK) : 0;
  const int k_warp = FuseSilu ? (warp - proj * SplitK) : warp;

  const int q = lane >> 2;
  const int t = lane & 3;
  const uint32_t sh = static_cast<uint32_t>((3 - t) << 2);

  const int out_tile = static_cast<int>(blockIdx.x);
  const int row_base = static_cast<int>(blockIdx.y) * (MTiles * 8);
  const int n_tiles = n_out >> 5;
  const int tile = out_tile + proj * n_tiles;
  const int groups_k16 = k >> 4;

  const int g_begin = (k_warp * groups_k16) / SplitK;
  const int g_end = ((k_warp + 1) * groups_k16) / SplitK;

  float acc01[MTiles][4];
  float acc23[MTiles][4];
#pragma unroll
  for (int mt = 0; mt < MTiles; ++mt) {
    acc01[mt][0] = 0.0f;
    acc01[mt][1] = 0.0f;
    acc01[mt][2] = 0.0f;
    acc01[mt][3] = 0.0f;
    acc23[mt][0] = 0.0f;
    acc23[mt][1] = 0.0f;
    acc23[mt][2] = 0.0f;
    acc23[mt][3] = 0.0f;
  }

  if (g_begin < g_end) {
    const uint4* code_u4_ptr =
        reinterpret_cast<const uint4*>(codes) +
        (static_cast<size_t>(tile) * groups_k16 + g_begin) * 16 + q * 2;
    const uint32_t* scale_u32_ptr =
        reinterpret_cast<const uint32_t*>(scales) +
        (static_cast<size_t>(tile) * groups_k16 + g_begin) * 8 + q;

    const half* a_base = a_fp16 + g_begin * 16 + t * 2;
    int r_off[MTiles];
    if constexpr (!UseMmaA) {
#pragma unroll
      for (int mt = 0; mt < MTiles; ++mt) {
        const int r = row_base + mt * 8 + q;
        const int rc = (r < m) ? r : (m - 1);
        r_off[mt] = rc * k;
      }
    }

    const int num_b16 = (m + 15) >> 4;
    const int by0 = (MTiles <= 2) ? static_cast<int>(blockIdx.y)
                                  : (static_cast<int>(blockIdx.y) * 2);
    const int by1 = (by0 + 1 < num_b16) ? (by0 + 1) : (num_b16 - 1);
    const uint4* am0_ptr =
        UseMmaA
            ? (a_mma16 +
               (static_cast<size_t>(by0) * groups_k16 + g_begin) * 32 + lane)
            : nullptr;
    const uint4* am1_ptr =
        (UseMmaA && MTiles > 2)
            ? (a_mma16 +
               (static_cast<size_t>(by1) * groups_k16 + g_begin) * 32 + lane)
            : nullptr;

    const uint32_t k32768_bits = 0x78007800u;
    const half2 k32768 = *reinterpret_cast<const half2*>(&k32768_bits);

    auto compute_grp = [&](uint4 q01, uint4 q23, uint32_t sc4, uint4 bv0,
                           uint4 bv1) {
      half2 s01, s23;
      fp8x4_linear_to_half2x2_unscaled(sc4, s01, s23);
      s01 = __hmul2(s01, k32768);
      s23 = __hmul2(s23, k32768);

      const half2 sc0 = __low2half2(s01);
      const half2 sc1 = __high2half2(s01);
      const half2 sc2 = __low2half2(s23);
      const half2 sc3 = __high2half2(s23);

      const uint32_t a0 = extract_qpn2_pair_sm80(q01.x, sh, sc0);
      const uint32_t a1 = extract_qpn2_pair_sm80(q01.z, sh, sc1);
      const uint32_t a2 = extract_qpn2_pair_sm80(q01.y, sh, sc0);
      const uint32_t a3 = extract_qpn2_pair_sm80(q01.w, sh, sc1);

      const uint32_t c0 = extract_qpn2_pair_sm80(q23.x, sh, sc2);
      const uint32_t c1 = extract_qpn2_pair_sm80(q23.z, sh, sc3);
      const uint32_t c2 = extract_qpn2_pair_sm80(q23.y, sh, sc2);
      const uint32_t c3 = extract_qpn2_pair_sm80(q23.w, sh, sc3);

      if constexpr (UseMmaA) {
        // mt = 0
        onecat::sm80::mma_m16n8k16_f16_f32(
            acc01[0][0], acc01[0][1], acc01[0][2], acc01[0][3], a0, a1, a2, a3,
            bv0.x, bv0.y, acc01[0][0], acc01[0][1], acc01[0][2], acc01[0][3]);
        onecat::sm80::mma_m16n8k16_f16_f32(
            acc23[0][0], acc23[0][1], acc23[0][2], acc23[0][3], c0, c1, c2, c3,
            bv0.x, bv0.y, acc23[0][0], acc23[0][1], acc23[0][2], acc23[0][3]);
        if constexpr (MTiles >= 2) {
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc01[1][0], acc01[1][1], acc01[1][2], acc01[1][3], a0, a1, a2,
              a3, bv0.z, bv0.w, acc01[1][0], acc01[1][1], acc01[1][2],
              acc01[1][3]);
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc23[1][0], acc23[1][1], acc23[1][2], acc23[1][3], c0, c1, c2,
              c3, bv0.z, bv0.w, acc23[1][0], acc23[1][1], acc23[1][2],
              acc23[1][3]);
        }
        if constexpr (MTiles >= 3) {
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc01[2][0], acc01[2][1], acc01[2][2], acc01[2][3], a0, a1, a2,
              a3, bv1.x, bv1.y, acc01[2][0], acc01[2][1], acc01[2][2],
              acc01[2][3]);
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc23[2][0], acc23[2][1], acc23[2][2], acc23[2][3], c0, c1, c2,
              c3, bv1.x, bv1.y, acc23[2][0], acc23[2][1], acc23[2][2],
              acc23[2][3]);
        }
        if constexpr (MTiles >= 4) {
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc01[3][0], acc01[3][1], acc01[3][2], acc01[3][3], a0, a1, a2,
              a3, bv1.z, bv1.w, acc01[3][0], acc01[3][1], acc01[3][2],
              acc01[3][3]);
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc23[3][0], acc23[3][1], acc23[3][2], acc23[3][3], c0, c1, c2,
              c3, bv1.z, bv1.w, acc23[3][0], acc23[3][1], acc23[3][2],
              acc23[3][3]);
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
          const half* ap = a_base + r_off[mt];
          const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(ap));
          const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(ap + 8));
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc01[mt][0], acc01[mt][1], acc01[mt][2], acc01[mt][3], a0, a1,
              a2, a3, b0, b1, acc01[mt][0], acc01[mt][1], acc01[mt][2],
              acc01[mt][3]);
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc23[mt][0], acc23[mt][1], acc23[mt][2], acc23[mt][3], c0, c1,
              c2, c3, b0, b1, acc23[mt][0], acc23[mt][1], acc23[mt][2],
              acc23[mt][3]);
        }
        a_base += 16;
      }
    };

    auto load_bv0 = [&]() -> uint4 {
      if constexpr (UseMmaA) {
        if constexpr (MTiles == 1) {
          const uint2 lo = __ldg(reinterpret_cast<const uint2*>(am0_ptr));
          am0_ptr += 32;
          return make_uint4(lo.x, lo.y, 0u, 0u);
        } else {
          const uint4 v = __ldg(am0_ptr);
          am0_ptr += 32;
          return v;
        }
      } else {
        return make_uint4(0u, 0u, 0u, 0u);
      }
    };
    auto load_bv1 = [&]() -> uint4 {
      if constexpr (UseMmaA && MTiles > 2) {
        if constexpr (MTiles == 3) {
          const uint2 lo = __ldg(reinterpret_cast<const uint2*>(am1_ptr));
          am1_ptr += 32;
          return make_uint4(lo.x, lo.y, 0u, 0u);
        } else {
          const uint4 v = __ldg(am1_ptr);
          am1_ptr += 32;
          return v;
        }
      } else {
        return make_uint4(0u, 0u, 0u, 0u);
      }
    };

    if constexpr (MTiles <= 2) {
      uint4 q01 = __ldg(code_u4_ptr);
      uint4 q23 = __ldg(code_u4_ptr + 1);
      uint32_t sc4 = __ldg(scale_u32_ptr);
      uint4 bv0 = load_bv0();
      code_u4_ptr += 16;
      scale_u32_ptr += 8;
      const int body = g_end - g_begin - 1;
#pragma unroll 2
      for (int it = 0; it < body; ++it) {
        const uint4 nq01 = __ldg(code_u4_ptr);
        const uint4 nq23 = __ldg(code_u4_ptr + 1);
        const uint32_t nsc4 = __ldg(scale_u32_ptr);
        const uint4 nbv0 = load_bv0();
        code_u4_ptr += 16;
        scale_u32_ptr += 8;
        compute_grp(q01, q23, sc4, bv0, make_uint4(0u, 0u, 0u, 0u));
        q01 = nq01;
        q23 = nq23;
        sc4 = nsc4;
        bv0 = nbv0;
      }
      compute_grp(q01, q23, sc4, bv0, make_uint4(0u, 0u, 0u, 0u));
    } else {
      const int n_iters = g_end - g_begin;
#pragma unroll 2
      for (int it = 0; it < n_iters; ++it) {
        const uint4 q01 = __ldg(code_u4_ptr);
        const uint4 q23 = __ldg(code_u4_ptr + 1);
        const uint32_t sc4 = __ldg(scale_u32_ptr);
        const uint4 bv0 = load_bv0();
        const uint4 bv1 = load_bv1();
        code_u4_ptr += 16;
        scale_u32_ptr += 8;
        compute_grp(q01, q23, sc4, bv0, bv1);
      }
    }
  }

  const int col_base_q = (q & 3) * 8 + ((q >= 4) ? 4 : 0);
  const int r0 = t * 2;
  const int r1 = t * 2 + 1;
  const float eff_gs = global_scale * 128.0f;

  for (int mt = 0; mt < MTiles; ++mt) {
    smem[proj][k_warp][r0][col_base_q + 0] = acc01[mt][0];
    smem[proj][k_warp][r1][col_base_q + 0] = acc01[mt][1];
    smem[proj][k_warp][r0][col_base_q + 1] = acc01[mt][2];
    smem[proj][k_warp][r1][col_base_q + 1] = acc01[mt][3];
    smem[proj][k_warp][r0][col_base_q + 2] = acc23[mt][0];
    smem[proj][k_warp][r1][col_base_q + 2] = acc23[mt][1];
    smem[proj][k_warp][r0][col_base_q + 3] = acc23[mt][2];
    smem[proj][k_warp][r1][col_base_q + 3] = acc23[mt][3];
    __syncthreads();

    if (threadIdx.x < 256) {
      const int r_loc = static_cast<int>(threadIdx.x) >> 5;
      const int c_loc = static_cast<int>(threadIdx.x) & 31;
      const int g_row = row_base + mt * 8 + r_loc;
      if (g_row < m) {
        float s0 = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) {
          s0 += smem[0][w][r_loc][c_loc];
        }
        float res;
        if constexpr (FuseSilu) {
          float s1 = 0.0f;
#pragma unroll
          for (int w = 0; w < SplitK; ++w) {
            s1 += smem[1][w][r_loc][c_loc];
          }
          res = silu_f32(s0 * eff_gs) * (s1 * eff_gs);
        } else {
          res = s0 * eff_gs;
        }
        const half h_val = __float2half_rn(res);
        const int g_col = out_tile * 32 + c_loc;
        if constexpr (UseSplit4) {
          sp.store(g_row, g_col, h_val);
        } else {
          if (output != nullptr) {
            output[static_cast<size_t>(g_row) * n_out + g_col] = h_val;
          }
          if (out_k16 != nullptr) {
            out_k16[k16_half_index(g_row, g_col, m)] = h_val;
          }
        }
      }
    }
    if (mt + 1 < MTiles) {
      __syncthreads();
    }
  }
}

template <bool FuseSilu, bool UseSplit4>
OnecatStatus dispatch_nvfp4_qpn2_sm80_impl(
    const uint8_t* codes, const uint8_t* scales, const half* a_fp16,
    const half* a_k16, float global_scale, half* output, half* out_k16,
    void* workspace, size_t workspace_bytes, Sm80Split4Out sp, int m, int n_out,
    int k, cudaStream_t stream) {
  (void)a_k16;
  if (codes == nullptr || scales == nullptr || n_out <= 0 || k <= 0 ||
      (n_out % 32) != 0 || (k % 16) != 0 || m <= 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (((reinterpret_cast<uintptr_t>(codes) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(scales) & 3u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (a_fp16 == nullptr || ((reinterpret_cast<uintptr_t>(a_fp16) & 3u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int n_tiles = n_out >> 5;
  const int groups_k16 = k >> 4;

  // M == 1: Shuffle-free HFMA2 warp GEMV.
  if (m == 1 && ((reinterpret_cast<uintptr_t>(a_fp16) & 15u) == 0u)) {
    const dim3 g(static_cast<unsigned>(n_tiles), 1u);
    if constexpr (FuseSilu) {
      if (n_tiles <= 256 && groups_k16 >= 128) {
        nvfp4_qpn2_sm80_gemv_m1_kernel<8, true, false><<<g, 512, 0, stream>>>(
            codes, scales, a_fp16, global_scale, output, out_k16, sp, n_out, k);
      } else {
        nvfp4_qpn2_sm80_gemv_m1_kernel<4, true, false><<<g, 256, 0, stream>>>(
            codes, scales, a_fp16, global_scale, output, out_k16, sp, n_out, k);
      }
    } else if (n_tiles <= 256 && groups_k16 >= 128) {
      nvfp4_qpn2_sm80_gemv_m1_kernel<16, false, UseSplit4>
          <<<g, 512, 0, stream>>>(codes, scales, a_fp16, global_scale, output,
                                  out_k16, sp, n_out, k);
    } else {
      nvfp4_qpn2_sm80_gemv_m1_kernel<8, false, UseSplit4>
          <<<g, 256, 0, stream>>>(codes, scales, a_fp16, global_scale, output,
                                  out_k16, sp, n_out, k);
    }
    return check_kernel_launch("nvfp4_qpn2_sm80_gemv_m1_kernel");
  }

  // M >= 2: Pack A into coalesced a_mma16 in workspace if sufficient & non-aliasing.
  const int num_b16 = ceil_div(m, 16);
  const size_t need_bytes =
      static_cast<size_t>(num_b16) * groups_k16 * 32u * sizeof(uint4);
  uint4* a_mma16 = nullptr;
  if (workspace != nullptr && workspace_bytes >= need_bytes) {
    const uintptr_t ws_raw = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t ws_al = (ws_raw + 15u) & ~static_cast<uintptr_t>(15u);
    const size_t pad = static_cast<size_t>(ws_al - ws_raw);
    if (workspace_bytes >= pad + need_bytes) {
      const uintptr_t ws_end = ws_al + need_bytes;
      const uintptr_t a_beg = reinterpret_cast<uintptr_t>(a_fp16);
      const uintptr_t a_end =
          a_beg + static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(half);
      const bool aliases_a = !(a_end <= ws_al || a_beg >= ws_end);
      bool aliases_out = false;
      if constexpr (!UseSplit4) {
        if (output != nullptr) {
          const uintptr_t o_beg = reinterpret_cast<uintptr_t>(output);
          const uintptr_t o_end =
              o_beg + static_cast<size_t>(m) * static_cast<size_t>(n_out) *
                          sizeof(half);
          aliases_out = !(o_end <= ws_al || o_beg >= ws_end);
        }
      }
      if (!aliases_a && !aliases_out) {
        a_mma16 = reinterpret_cast<uint4*>(ws_al);
        const dim3 pg(static_cast<unsigned>(ceil_div(groups_k16, 4)),
                      static_cast<unsigned>(num_b16));
        pack_a_mma16_sm80_kernel<<<pg, 128, 0, stream>>>(a_fp16, a_mma16, m, k);
        const OnecatStatus pst =
            check_kernel_launch("pack_a_mma16_sm80_kernel");
        if (pst != ONECAT_OK) return pst;
      }
    }
  }

  auto launch_mma = [&]<int MT, bool UseMmaA>() {
    const unsigned gy = static_cast<unsigned>(ceil_div(m, MT * 8));
    const dim3 g(static_cast<unsigned>(n_tiles), gy);
    if constexpr (FuseSilu) {
      if constexpr (MT <= 2) {
        if (n_tiles <= 256 && groups_k16 >= 128) {
          nvfp4_qpn2_sm80_mma_kernel<MT, 8, true, false, UseMmaA>
              <<<g, 512, 0, stream>>>(codes, scales, a_fp16, a_mma16,
                                      global_scale, output, out_k16, sp, m,
                                      n_out, k);
        } else {
          nvfp4_qpn2_sm80_mma_kernel<MT, 4, true, false, UseMmaA>
              <<<g, 256, 0, stream>>>(codes, scales, a_fp16, a_mma16,
                                      global_scale, output, out_k16, sp, m,
                                      n_out, k);
        }
      } else {
        nvfp4_qpn2_sm80_mma_kernel<MT, 4, true, false, UseMmaA>
            <<<g, 256, 0, stream>>>(codes, scales, a_fp16, a_mma16,
                                    global_scale, output, out_k16, sp, m, n_out,
                                    k);
      }
    } else if constexpr (MT <= 2) {
      if (n_tiles <= 256 && groups_k16 >= 128) {
        nvfp4_qpn2_sm80_mma_kernel<MT, 16, false, UseSplit4, UseMmaA>
            <<<g, 512, 0, stream>>>(codes, scales, a_fp16, a_mma16,
                                    global_scale, output, out_k16, sp, m, n_out,
                                    k);
      } else {
        nvfp4_qpn2_sm80_mma_kernel<MT, 8, false, UseSplit4, UseMmaA>
            <<<g, 256, 0, stream>>>(codes, scales, a_fp16, a_mma16,
                                    global_scale, output, out_k16, sp, m, n_out,
                                    k);
      }
    } else {
      nvfp4_qpn2_sm80_mma_kernel<MT, 8, false, UseSplit4, UseMmaA>
          <<<g, 256, 0, stream>>>(codes, scales, a_fp16, a_mma16, global_scale,
                                  output, out_k16, sp, m, n_out, k);
    }
    return check_kernel_launch("nvfp4_qpn2_sm80_mma_kernel");
  };

  if (a_mma16 != nullptr) {
    if (m <= 8) return launch_mma.template operator()<1, true>();
    if (m <= 16) return launch_mma.template operator()<2, true>();
    if (m <= 24) return launch_mma.template operator()<3, true>();
    return launch_mma.template operator()<4, true>();
  }
  if (m <= 8) return launch_mma.template operator()<1, false>();
  if (m <= 16) return launch_mma.template operator()<2, false>();
  if (m <= 24) return launch_mma.template operator()<3, false>();
  return launch_mma.template operator()<4, false>();
}

}  // namespace

OnecatStatus launch_nvfp4_qpn2_sm80(const uint8_t* codes, const uint8_t* scales,
                                    const half* a_fp16, const half* a_k16,
                                    float global_scale, half* output,
                                    half* out_k16, void* workspace,
                                    size_t workspace_bytes, int m, int n_out,
                                    int k, bool fuse_silu_mul,
                                    cudaStream_t stream) {
  Sm80Split4Out empty_sp{};
  if (fuse_silu_mul) {
    return dispatch_nvfp4_qpn2_sm80_impl<true, false>(
        codes, scales, a_fp16, a_k16, global_scale, output, out_k16, workspace,
        workspace_bytes, empty_sp, m, n_out, k, stream);
  }
  return dispatch_nvfp4_qpn2_sm80_impl<false, false>(
      codes, scales, a_fp16, a_k16, global_scale, output, out_k16, workspace,
      workspace_bytes, empty_sp, m, n_out, k, stream);
}

OnecatStatus launch_nvfp4_qpn2_split4_sm80(
    const uint8_t* codes, const uint8_t* scales, const half* a_fp16,
    const half* a_k16, float global_scale, half* out0, half* out1, half* out2,
    half* out3, int w0, int w1, int w2, int w3, void* workspace,
    size_t workspace_bytes, int m, int k, cudaStream_t stream) {
  Sm80Split4Out sp{out0, out1, out2, out3, w0, w1, w2, w3};
  const int n_total = w0 + w1 + w2 + w3;
  return dispatch_nvfp4_qpn2_sm80_impl<false, true>(
      codes, scales, a_fp16, a_k16, global_scale, nullptr, nullptr, workspace,
      workspace_bytes, sp, m, n_total, k, stream);
}

}  // namespace onecat::sm70::nvfp4_detail
