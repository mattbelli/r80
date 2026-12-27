// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Native Ampere SM80 Coalesced cp.async.cg FP16 Skinny MMA
// (M = 2..32, N >= 128, K >= 512, K % 32 == 0).
//
// Eliminates the separate A-packing kernel launch and 4-byte strided B loads of
// the legacy skinny MMA path by issuing 128-bit cp.async.cg (L2-bypass) copies
// along contiguous weight rows (256B or 512B per warp) into bank-conflict-free
// multi-stage SMEM, then executing permutation-invariant mma.sync.m16n8k16
// directly from register fragments (zero shuffles, zero workspace for sp=1,
// deterministic 2D Split-K for small N, full alpha/beta/bias support).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0B.
#pragma once

#include "../common/sm80_mma_compat.cuh"
#include "fp16_gemm_common.cuh"

#include <algorithm>

namespace onecat::sm80::fp16_skinny {

static __device__ __forceinline__ void cp_async_cg_16(void* smem_ptr,
                                                      const void* glob_ptr) {
  const uint32_t saddr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(saddr), "l"(glob_ptr)
               : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

// ============================================================================
// 1. N_tile=8, M<=8 3-Stage Bank-Free cp.async.cg Native m16n8k16 Kernel
//    - 1 cp.async.cg per thread (256B/row for kWarps=4, 512B/row for kWarps=8)
//    - 3 stages -> 1 __syncthreads() per K-tile, 0 bank conflicts (stride%8==4)
//    - 2x finer grid.x = N/8 for balanced SM occupancy on medium N / short K.
// ============================================================================
template <int kWarps>
__global__ __launch_bounds__(kWarps * 32, (kWarps == 4 ? 6 : 4)) void
fp16_skinny_n8_cpasync3_sm80_kernel(const half* __restrict__ a,
                                    const half* __restrict__ b,
                                    const half* __restrict__ bias,
                                    half* __restrict__ c, float alpha,
                                    float beta, int m, int n, int k) {
  constexpr int kStages = 3;
  constexpr int kTileU4 = 4 * kWarps;
  constexpr int kSmemStride = kTileU4 + 4;  // % 8 == 4 -> 0 bank conflicts
  __shared__ uint4 smem_b[kStages][8][kSmemStride];
  __shared__ float smem_c[kWarps][8][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane >> 2;
  const int t = lane & 3;
  const int col_base = static_cast<int>(blockIdx.x) * 8;

  const int k_u4 = k >> 3;
  const int n_tiles = k_u4 / kTileU4;

  const int cp_r = tid / kTileU4;
  const int cp_c = tid % kTileU4;
  const uint4* b_cp = reinterpret_cast<const uint4*>(
                          b + static_cast<size_t>(col_base + cp_r) * k) +
                      cp_c;

  auto issue_tile = [&](int tile_idx, int stage) {
    cp_async_cg_16(&smem_b[stage][cp_r][cp_c], b_cp + tile_idx * kTileU4);
    cp_async_commit();
  };

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const uint4* a_u4 = reinterpret_cast<const uint4*>(a);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int sc = warp * 4 + t;

  if (n_tiles >= 1) issue_tile(0, 0);
  if (n_tiles >= 2) issue_tile(1, 1);

  int cur_stage = 0;
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int a_k_off = tile * kTileU4 + sc;
    const uint4 x0 =
        (q < m) ? __ldg(a_u4 + static_cast<size_t>(q) * k_u4 + a_k_off) : z4;

    if (tile + 1 < n_tiles) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const uint4 bv = smem_b[cur_stage][q][sc];
    const int nxt_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
    const int free_stage = (nxt_stage == 2) ? 0 : (nxt_stage + 1);
    if (tile + 2 < n_tiles) {
      issue_tile(tile + 2, free_stage);
    }

    onecat::sm80::mma_m16n8k16_f16_f32(acc0, acc1, acc2, acc3, x0.x, 0u, x0.z,
                                       0u, bv.x, bv.z, acc0, acc1, acc2, acc3);
    onecat::sm80::mma_m16n8k16_f16_f32(acc0, acc1, acc2, acc3, x0.y, 0u, x0.w,
                                       0u, bv.y, bv.w, acc0, acc1, acc2, acc3);
    cur_stage = nxt_stage;
  }

  // Tail K not divisible by (32 * kWarps); caller guarantees K % 32 == 0.
  const int done_u4 = n_tiles * kTileU4;
  if (done_u4 < k_u4) {
    const int rem_groups32 = (k_u4 - done_u4) >> 2;
    if (warp < rem_groups32) {
      const int u4_off = done_u4 + sc;
      const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(
                                  b + static_cast<size_t>(col_base + q) * k) +
                              u4_off);
      const uint4 x0 =
          (q < m) ? __ldg(a_u4 + static_cast<size_t>(q) * k_u4 + u4_off) : z4;
      onecat::sm80::mma_m16n8k16_f16_f32(acc0, acc1, acc2, acc3, x0.x, 0u, x0.z,
                                         0u, bv.x, bv.z, acc0, acc1, acc2,
                                         acc3);
      onecat::sm80::mma_m16n8k16_f16_f32(acc0, acc1, acc2, acc3, x0.y, 0u, x0.w,
                                         0u, bv.y, bv.w, acc0, acc1, acc2,
                                         acc3);
    }
  }

  smem_c[warp][q][t * 2] = acc0;
  smem_c[warp][q][t * 2 + 1] = acc1;
  __syncthreads();
  if (tid < 64) {
    const int r_loc = tid >> 3;
    const int c_loc = tid & 7;
    if (r_loc < m) {
      float s = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        s += smem_c[w][r_loc][c_loc];
      }
      float val = s * alpha;
      if (bias != nullptr) {
        val += __half2float(__ldg(bias + col_base + c_loc));
      }
      const size_t oidx = static_cast<size_t>(r_loc) * n + col_base + c_loc;
      if (beta != 0.0f) {
        val += beta * __half2float(c[oidx]);
      }
      c[oidx] = __float2half_rn(val);
    }
  }
}

// ============================================================================
// 2. N_tile=16, M=2..32 2-Stage Bank-Free cp.async.cg + Optional 2D Split-K
//    - 8 warps (256t), 512B contiguous per row, 0 bank conflicts (stride=36).
//    - grid.x = N/16, grid.y = SplitBlocks (>= 1).
// ============================================================================
template <int MTiles, bool WritePartial>
__global__ __launch_bounds__(256, 2) void fp16_skinny_n16_cpasync2_sm80_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    const half* __restrict__ bias, void* __restrict__ c_or_partial, float alpha,
    float beta, int m, int n, int k) {
  static_assert(MTiles >= 1 && MTiles <= 4, "MTiles must be 1..4");
  constexpr int kWarps = 8;
  constexpr int kTileU4 = 32;  // 256 FP16 = 512B contiguous per row
  constexpr int kSmemStride = kTileU4 + 4;  // % 8 == 4 -> 0 bank conflicts
  __shared__ uint4 smem_b[2][16][kSmemStride];
  __shared__ float smem_c[kWarps][8][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane >> 2;
  const int t = lane & 3;
  const int col_base = static_cast<int>(blockIdx.x) * 16;
  const int split_id = static_cast<int>(blockIdx.y);
  const int num_splits = static_cast<int>(gridDim.y);

  const int k_u4 = k >> 3;
  const int total_tiles = k_u4 / kTileU4;
  const int tile_beg = (split_id * total_tiles) / num_splits;
  const int tile_end = ((split_id + 1) * total_tiles) / num_splits;
  const int n_tiles = tile_end - tile_beg;

  const int cp_r0 = tid >> 5;   // 0..7
  const int cp_c = tid & 31;    // 0..31 (32 contiguous threads = 512B!)
  const uint4* b_r0 = reinterpret_cast<const uint4*>(
                          b + static_cast<size_t>(col_base + cp_r0) * k) +
                      cp_c;
  const uint4* b_r1 = reinterpret_cast<const uint4*>(
                          b + static_cast<size_t>(col_base + cp_r0 + 8) * k) +
                      cp_c;

  auto issue_tile = [&](int tile_idx, int stage) {
    const int k_off = tile_idx * kTileU4;
    cp_async_cg_16(&smem_b[stage][cp_r0][cp_c], b_r0 + k_off);
    cp_async_cg_16(&smem_b[stage][cp_r0 + 8][cp_c], b_r1 + k_off);
    cp_async_commit();
  };

  float acc[MTiles][4];
#pragma unroll
  for (int mt = 0; mt < MTiles; ++mt) {
    acc[mt][0] = 0.0f;
    acc[mt][1] = 0.0f;
    acc[mt][2] = 0.0f;
    acc[mt][3] = 0.0f;
  }

  const uint4* a_u4 = reinterpret_cast<const uint4*>(a);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int sc = warp * 4 + t;

  if (n_tiles > 0) issue_tile(tile_beg, 0);
  for (int i = 0; i < n_tiles; ++i) {
    const int tile = tile_beg + i;
    const int cur = i & 1;
    const int nxt = cur ^ 1;
    if (i + 1 < n_tiles) issue_tile(tile + 1, nxt);

    const int a_k_off = tile * kTileU4 + sc;
    uint4 av[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
      const int mr = mt * 8 + q;
      av[mt] =
          (mr < m) ? __ldg(a_u4 + static_cast<size_t>(mr) * k_u4 + a_k_off) : z4;
    }

    if (i + 1 < n_tiles) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const uint4 b0 = smem_b[cur][q][sc];
    const uint4 b1 = smem_b[cur][q + 8][sc];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
      onecat::sm80::mma_m16n8k16_f16_f32(
          acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], b0.x, b1.x, b0.z,
          b1.z, av[mt].x, av[mt].z, acc[mt][0], acc[mt][1], acc[mt][2],
          acc[mt][3]);
      onecat::sm80::mma_m16n8k16_f16_f32(
          acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], b0.y, b1.y, b0.w,
          b1.w, av[mt].y, av[mt].w, acc[mt][0], acc[mt][1], acc[mt][2],
          acc[mt][3]);
    }
    if (i + 1 < n_tiles) __syncthreads();
  }

  // Last split handles tail K not divisible by 256 (caller guarantees K % 32 == 0).
  if (split_id == num_splits - 1) {
    const int done_u4 = total_tiles * kTileU4;
    if (done_u4 < k_u4) {
      const int rem_groups32 = (k_u4 - done_u4) >> 2;
      if (warp < rem_groups32) {
        const int u4_off = done_u4 + sc;
        const uint4 b0 = __ldcs(reinterpret_cast<const uint4*>(
                                    b + static_cast<size_t>(col_base + q) * k) +
                                u4_off);
        const uint4 b1 =
            __ldcs(reinterpret_cast<const uint4*>(
                       b + static_cast<size_t>(col_base + 8 + q) * k) +
                   u4_off);
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
          const int mr = mt * 8 + q;
          const uint4 av =
              (mr < m) ? __ldg(a_u4 + static_cast<size_t>(mr) * k_u4 + u4_off)
                       : z4;
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], b0.x, b1.x, b0.z,
              b1.z, av.x, av.z, acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
          onecat::sm80::mma_m16n8k16_f16_f32(
              acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], b0.y, b1.y, b0.w,
              b1.w, av.y, av.w, acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
        }
      }
    }
  }

  const int r0 = t * 2;
  const int r1 = t * 2 + 1;
#pragma unroll
  for (int mt = 0; mt < MTiles; ++mt) {
    smem_c[warp][r0][q] = acc[mt][0];
    smem_c[warp][r1][q] = acc[mt][1];
    smem_c[warp][r0][q + 8] = acc[mt][2];
    smem_c[warp][r1][q + 8] = acc[mt][3];
    __syncthreads();
    if (tid < 128) {
      const int r_loc = tid >> 4;
      const int c_loc = tid & 15;
      const int g_row = mt * 8 + r_loc;
      if (g_row < m) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          s += smem_c[w][r_loc][c_loc];
        }
        if constexpr (WritePartial) {
          float* pp = static_cast<float*>(c_or_partial);
          pp[(static_cast<size_t>(split_id) * m + g_row) * n + col_base +
             c_loc] = s;
        } else {
          float val = s * alpha;
          if (bias != nullptr) {
            val += __half2float(__ldg(bias + col_base + c_loc));
          }
          const size_t oidx =
              static_cast<size_t>(g_row) * n + col_base + c_loc;
          half* cp = static_cast<half*>(c_or_partial);
          if (beta != 0.0f) {
            val += beta * __half2float(cp[oidx]);
          }
          cp[oidx] = __float2half_rn(val);
        }
      }
    }
    if (mt + 1 < MTiles) __syncthreads();
  }
}

__global__ __launch_bounds__(256, 4) void fp16_skinny_splitk_reduce_sm80_kernel(
    const float* __restrict__ partial, const half* __restrict__ bias,
    half* __restrict__ c, float alpha, float beta, int m, int n,
    int num_splits) {
  const size_t total = static_cast<size_t>(m) * n;
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (idx >= total) return;
  float s = 0.0f;
  for (int sp = 0; sp < num_splits; ++sp) {
    s += __ldg(partial + static_cast<size_t>(sp) * total + idx);
  }
  float val = s * alpha;
  if (bias != nullptr) {
    const int col = static_cast<int>(idx % static_cast<size_t>(n));
    val += __half2float(__ldg(bias + col));
  }
  if (beta != 0.0f) {
    val += beta * __half2float(c[idx]);
  }
  c[idx] = __float2half_rn(val);
}

inline int choose_n16_splitk(int n, int k) {
  const int n_tiles = n >> 4;
  const int total_k_tiles = k >> 8;  // K / 256
  if (n_tiles >= 128 || total_k_tiles < 4) return 1;
  const int want = (324 + n_tiles - 1) / n_tiles;
  const int max_by_k = total_k_tiles / 2;
  return std::max(1, std::min(want, std::min(max_by_k, 8)));
}

inline bool range_disjoint(uintptr_t a0, uintptr_t a1, uintptr_t b0,
                           uintptr_t b1) {
  return a1 <= b0 || a0 >= b1;
}

inline bool try_launch_fp16_skinny_mma_sm80(OnecatSession sess,
                                            const OnecatGemmFp16Desc* desc,
                                            cudaStream_t cu_stream,
                                            OnecatStatus* out_st) {
  if (desc->m < 2 || desc->m > 32 || desc->n < 128 || (desc->n & 7) != 0 ||
      desc->k < 512 || (desc->k & 31) != 0 || desc->out_fp32) {
    return false;
  }
  const uintptr_t a_beg = reinterpret_cast<uintptr_t>(desc->a);
  const uintptr_t b_beg = reinterpret_cast<uintptr_t>(desc->b);
  if (((a_beg | b_beg) & 15u) != 0u) {
    return false;
  }
  const bool n_mult16 = ((desc->n & 15) == 0);
  if (desc->m > 8 && !n_mult16) {
    return false;
  }

  const auto* a = static_cast<const half*>(desc->a);
  const auto* b = static_cast<const half*>(desc->b);
  const auto* bias = static_cast<const half*>(desc->bias);
  auto* c = static_cast<half*>(desc->c);

  // M <= 8 fast path:
  //   - Small N <= 1024 & K >= 2048 & N%16==0: N16 2D Split-K saturates 108 SMs.
  //   - Large N >= 5120 & K >= 4096 & N%16==0: N16 sp=1 achieves ~1.5 TB/s.
  //   - Medium N or shorter K: N8 3-stage cp.async (2x finer grid, 1 launch).
  if (desc->m <= 8) {
    const bool want_n16_splitk = n_mult16 && desc->n <= 1024 && desc->k >= 2048;
    const bool want_n16_large = n_mult16 && desc->n >= 5120 && desc->k >= 4096;
    if (!want_n16_splitk && !want_n16_large) {
      const unsigned gx = static_cast<unsigned>(desc->n >> 3);
      if (desc->k <= 2816) {
        fp16_skinny_n8_cpasync3_sm80_kernel<4><<<gx, 128, 0, cu_stream>>>(
            a, b, bias, c, desc->alpha, desc->beta, desc->m, desc->n, desc->k);
      } else {
        fp16_skinny_n8_cpasync3_sm80_kernel<8><<<gx, 256, 0, cu_stream>>>(
            a, b, bias, c, desc->alpha, desc->beta, desc->m, desc->n, desc->k);
      }
      *out_st = onecat::sm70::check_kernel_launch(
          "fp16_skinny_n8_cpasync3_sm80_kernel");
      return true;
    }
  }

  // N16 path (M=9..32, plus M<=8 small-N Split-K and large-N >= 5120).
  int sp = 1;
  if (((desc->m <= 8 && desc->n <= 1024) ||
       (desc->m > 8 && desc->n < 1536)) &&
      desc->k >= 2048) {
    sp = choose_n16_splitk(desc->n, desc->k);
  }

  float* partial_ptr = nullptr;
  if (sp > 1) {
    const size_t need_bytes = static_cast<size_t>(sp) *
                              static_cast<size_t>(desc->m) *
                              static_cast<size_t>(desc->n) * sizeof(float);
    size_t ws_bytes = 0;
    void* ws = onecat::detail::unwrap_cublas_ws(sess, &ws_bytes);
    if (ws != nullptr) {
      const uintptr_t ws_raw = reinterpret_cast<uintptr_t>(ws);
      const uintptr_t ws_al = (ws_raw + 15u) & ~static_cast<uintptr_t>(15u);
      const size_t pad = static_cast<size_t>(ws_al - ws_raw);
      if (ws_bytes >= pad + need_bytes) {
        const uintptr_t ws_end = ws_al + need_bytes;
        const uintptr_t a_end =
            a_beg + static_cast<size_t>(desc->m) * desc->k * sizeof(half);
        const uintptr_t b_end =
            b_beg + static_cast<size_t>(desc->n) * desc->k * sizeof(half);
        const uintptr_t c_beg = reinterpret_cast<uintptr_t>(desc->c);
        const uintptr_t c_end =
            c_beg + static_cast<size_t>(desc->m) * desc->n * sizeof(half);
        bool ok = range_disjoint(a_beg, a_end, ws_al, ws_end) &&
                  range_disjoint(b_beg, b_end, ws_al, ws_end) &&
                  range_disjoint(c_beg, c_end, ws_al, ws_end);
        if (ok && desc->bias != nullptr) {
          const uintptr_t bi_beg = reinterpret_cast<uintptr_t>(desc->bias);
          const uintptr_t bi_end =
              bi_beg + static_cast<size_t>(desc->n) * sizeof(half);
          ok = range_disjoint(bi_beg, bi_end, ws_al, ws_end);
        }
        if (ok) {
          partial_ptr = reinterpret_cast<float*>(ws_al);
        }
      }
    }
    if (partial_ptr == nullptr) {
      sp = 1;
    }
  }

  const dim3 grid(static_cast<unsigned>(desc->n >> 4),
                  static_cast<unsigned>(sp));
  auto launch_n16 = [&]<int MT>() -> OnecatStatus {
    if (sp == 1) {
      fp16_skinny_n16_cpasync2_sm80_kernel<MT, false>
          <<<grid, 256, 0, cu_stream>>>(a, b, bias, c, desc->alpha, desc->beta,
                                        desc->m, desc->n, desc->k);
      return onecat::sm70::check_kernel_launch(
          "fp16_skinny_n16_cpasync2_sm80_kernel");
    }
    fp16_skinny_n16_cpasync2_sm80_kernel<MT, true>
        <<<grid, 256, 0, cu_stream>>>(a, b, nullptr, partial_ptr, 1.0f, 0.0f,
                                      desc->m, desc->n, desc->k);
    const OnecatStatus st = onecat::sm70::check_kernel_launch(
        "fp16_skinny_n16_cpasync2_sm80_kernel(splitk)");
    if (st != ONECAT_OK) return st;
    const size_t total =
        static_cast<size_t>(desc->m) * static_cast<size_t>(desc->n);
    const unsigned rblocks = static_cast<unsigned>((total + 255u) >> 8);
    fp16_skinny_splitk_reduce_sm80_kernel<<<rblocks, 256, 0, cu_stream>>>(
        partial_ptr, bias, c, desc->alpha, desc->beta, desc->m, desc->n, sp);
    return onecat::sm70::check_kernel_launch(
        "fp16_skinny_splitk_reduce_sm80_kernel");
  };

  if (desc->m <= 8) {
    *out_st = launch_n16.template operator()<1>();
  } else if (desc->m <= 16) {
    *out_st = launch_n16.template operator()<2>();
  } else if (desc->m <= 24) {
    *out_st = launch_n16.template operator()<3>();
  } else {
    *out_st = launch_n16.template operator()<4>();
  }
  return true;
}

}  // namespace onecat::sm80::fp16_skinny
