// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Ampere SM80 Marlin MXFP4 Fast Decode MoE GEMM & KSum.
// Adapted from vllm-ampere-next dsv41_mxfp4_fast.cu (Apache-2.0):
//   - Weight-streaming Marlin MXFP4 E2M1 + UE8M0 m16n8k16 BF16 TensorCore decode
//     for both TP=3 (5120x1536 / 768x5120) and TP=4 (5120x1152 / 576x5120).
//   - Deterministic fixed-order FP32 split-K partials + fast_ksum, CUDA-graph safe.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>

namespace {

__device__ __forceinline__ __nv_bfloat162 mxf_u2b(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}

__device__ __forceinline__ uint32_t mxf_b2u(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void mxf_mma_bf16(float* c, uint32_t a0, uint32_t a1,
                                             uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mxf_mma_bf16_z(float* d, uint32_t a0,
                                               uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0,
                                               uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
}

__device__ __forceinline__ void mxf_cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s),
               "l"(gmem));
}

__device__ __forceinline__ void mxf_cp_commit() {
  asm volatile("cp.async.commit_group;\n");
}

__device__ __forceinline__ void mxf_cp_wait0() {
  asm volatile("cp.async.wait_group 0;\n");
}

__device__ __forceinline__ uint32_t mxf_pl(uint32_t t) {
  const uint32_t c = (t >> 6) & 0x01C001C0u;
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n"
      : "=r"(r)
      : "r"(t), "r"(0x80008000u), "r"(c));
  return r;
}

__device__ __forceinline__ void mxf_deq_raw_dq2(uint32_t q, uint32_t& a0,
                                                uint32_t& a1, uint32_t& a2,
                                                uint32_t& a3) {
  a0 = ((q & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
  a2 = ((q & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
  a1 = mxf_pl(q << 4);
  a3 = mxf_pl(q);
}

constexpr int kMxfWarps = 4;
constexpr uint32_t kMxfXPre = 0x71807180u;  // bf16x2 (2^100, 2^100)
constexpr float kMxfEpi = 67108864.0f;      // 2^26 = 2^126 / 2^100

template <int CR, int TW>
struct MxfFrags {
  uint32_t x[CR][2];
  uint2 s[CR / 2][TW];
};

template <int DQ, int R, int CR, int TW, int K, int N, bool W13>
__global__ void __launch_bounds__(
    kMxfWarps * 32,
    (CR * TW <= 2) ? 7
                   : ((CR * TW <= 4) ? 5
                                     : ((CR * TW <= 8) ? (DQ == 0 ? 5 : 4) : 2)))
    mxfp4_marlin_fast_gemm_kernel(
        const __nv_bfloat16* __restrict__ a, int64_t a_stride,
        const int4* __restrict__ w, const uint8_t* __restrict__ s,
        const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
        const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
        int topk, int n_slots, int* __restrict__ ctr,
        int* __restrict__ ctr_other, float* __restrict__ part,
        __nv_bfloat16* __restrict__ out) {
  static_assert(CR % 2 == 0 && R % CR == 0);
  static_assert(K % (16 * R) == 0 && N % (64 * TW) == 0);
  constexpr int CH = R / CR;
  constexpr int TG = N / 64 / TW;
  constexpr int KS = K / 16 / R;
  constexpr int SLOT = CR * TW * 32;
  extern __shared__ int4 smem_raw[];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int g = lane >> 2;
  const int c = lane & 3;
  int4* const ring0 = smem_raw + warp * (2 * SLOT) + lane;
  int4* const ring1 = ring0 + SLOT;
  if (blockIdx.x == 0 && threadIdx.x == 0) *ctr_other = 0;

  constexpr int krows = K >> 4;
  constexpr int wrow = N >> 1;
  const int nblk = ntpp[0] >> 3;
  if (nblk == 0) return;
  const int items = nblk * TG * KS;

  auto split = [&](int item, int& b, int& ks, int& t0) {
    t0 = (item % TG) * TW;
    const int rest = item / TG;
    ks = rest % KS;
    b = rest / KS;
  };

  int l_item = 0;
  int l_ch = 0;
  const int4* l_w = w;
  const uint8_t* l_s = s;
  const uint32_t* l_x = reinterpret_cast<const uint32_t*>(a);
  auto grab = [&]() {
    int v = 0;
    if (lane == 0) v = atomicAdd(ctr, 1);
    l_item = __shfl_sync(0xffffffffu, v, 0);
    l_ch = 0;
    if (l_item < items) {
      int b, ks, t0;
      split(l_item, b, ks, t0);
      const int e0 = eids[b];
      const int e = (e0 < 0) ? 0 : e0;
      const int r0 = ks * R;
      l_w = w + (static_cast<int64_t>(e) * krows + r0) * wrow + t0 * 32 + lane;
      l_s = s + (static_cast<int64_t>(e) * (K / 32) + (r0 >> 1)) * N +
            t0 * 64 + 8 * g;
      const int sid = sorted[b * 8 + g];
      const int arow =
          (e0 >= 0 && sid < n_slots) ? (W13 ? (sid / topk) : sid) : 0;
      l_x = reinterpret_cast<const uint32_t*>(
          a + static_cast<int64_t>(arow) * a_stride + r0 * 16 + 2 * c);
    }
  };

  auto load = [&](int4* dst, MxfFrags<CR, TW>& f) {
    const int4* src = l_w + l_ch * (CR * wrow);
#pragma unroll
    for (int i = 0; i < CR; ++i)
#pragma unroll
      for (int u = 0; u < TW; ++u)
        mxf_cp_async16(dst + (i * TW + u) * 32, src + i * wrow + u * 32);
    mxf_cp_commit();
    const uint8_t* sp = l_s + static_cast<int64_t>(l_ch * (CR / 2)) * N;
#pragma unroll
    for (int gi = 0; gi < CR / 2; ++gi)
#pragma unroll
      for (int u = 0; u < TW; ++u)
        f.s[gi][u] = __ldg(
            reinterpret_cast<const uint2*>(sp + static_cast<int64_t>(gi) * N +
                                           u * 64));
    const uint32_t* ap = l_x + l_ch * CR * 8;
#pragma unroll
    for (int i = 0; i < CR; ++i) {
      f.x[i][0] = __ldg(ap + i * 8);
      f.x[i][1] = __ldg(ap + i * 8 + 4);
    }
  };

  float acc[TW][4][4];
#pragma unroll
  for (int u = 0; u < TW; ++u)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[u][j][v] = 0.0f;

  auto epilogue = [&](int item) {
    int b, ks, t0;
    split(item, b, ks, t0);
    const bool ok = (eids[b] >= 0);
    const int s0 = sorted[b * 8 + 2 * c];
    const int s1 = sorted[b * 8 + 2 * c + 1];
    const bool v0 = ok && s0 < n_slots;
    const bool v1 = ok && s1 < n_slots;
    if constexpr (DQ != 0) {
#pragma unroll
      for (int u = 0; u < TW; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int v = 0; v < 4; ++v) acc[u][j][v] *= kMxfEpi;
    }
    if constexpr (W13) {
      float* p0 =
          part + (static_cast<int64_t>(ks) * n_slots + s0) * N + t0 * 64 + g;
      float* p1 =
          part + (static_cast<int64_t>(ks) * n_slots + s1) * N + t0 * 64 + g;
#pragma unroll
      for (int u = 0; u < TW; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (v0) p0[64 * u + 16 * j + 8 * h] = acc[u][j][2 * h];
            if (v1) p1[64 * u + 16 * j + 8 * h] = acc[u][j][2 * h + 1];
          }
    } else {
      const float w0 =
          v0 ? __bfloat162float(__float2bfloat16(topk_w[s0])) : 0.0f;
      const float w1 =
          v1 ? __bfloat162float(__float2bfloat16(topk_w[s1])) : 0.0f;
      __nv_bfloat16* o0 = out + static_cast<int64_t>(s0) * N + t0 * 64 + g;
      __nv_bfloat16* o1 = out + static_cast<int64_t>(s1) * N + t0 * 64 + g;
#pragma unroll
      for (int u = 0; u < TW; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (v0) {
              o0[64 * u + 16 * j + 8 * h] = __float2bfloat16(
                  __bfloat162float(__float2bfloat16(acc[u][j][2 * h])) * w0);
            }
            if (v1) {
              o1[64 * u + 16 * j + 8 * h] = __float2bfloat16(
                  __bfloat162float(__float2bfloat16(acc[u][j][2 * h + 1])) * w1);
            }
          }
    }
#pragma unroll
    for (int u = 0; u < TW; ++u)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int v = 0; v < 4; ++v) acc[u][j][v] = 0.0f;
  };

  MxfFrags<CR, TW> cur, nxt;
  grab();
  int c_item = l_item;
  int c_ch = 0;
  if (l_item < items) load(ring0, cur);
  int par = 0;
  while (c_item < items) {
    mxf_cp_wait0();
    if (++l_ch == CH) grab();
    const int4* cs = par ? ring1 : ring0;
    if (l_item < items) load(par ? ring0 : ring1, nxt);
    if constexpr (DQ == 0) {
#pragma unroll
      for (int gi = 0; gi < CR / 2; ++gi) {
#pragma unroll
        for (int u = 0; u < TW; ++u) {
          const uint32_t w0 = cur.s[gi][u].x;
          const uint32_t w1 = cur.s[gi][u].y;
          __nv_bfloat162 sc[4];
          sc[0] = mxf_u2b(((w0 & 0x00FF00FFu) + 0x007E007Eu) << 7);
          sc[1] = mxf_u2b((((w0 >> 8) & 0x00FF00FFu) + 0x007E007Eu) << 7);
          sc[2] = mxf_u2b(((w1 & 0x00FF00FFu) + 0x007E007Eu) << 7);
          sc[3] = mxf_u2b((((w1 >> 8) & 0x00FF00FFu) + 0x007E007Eu) << 7);
#pragma unroll
          for (int ii = 0; ii < 2; ++ii) {
            const int i = gi * 2 + ii;
            const int4 wv = cs[(i * TW + u) * 32];
            const uint32_t* qv = reinterpret_cast<const uint32_t*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t qj = qv[j];
              const __nv_bfloat162 sl = __low2bfloat162(sc[j]);
              const __nv_bfloat162 sh = __high2bfloat162(sc[j]);
              const uint32_t a0 = mxf_b2u(__hmul2(mxf_u2b(mxf_pl(qj << 12)), sl));
              const uint32_t a1 = mxf_b2u(__hmul2(mxf_u2b(mxf_pl(qj << 4)), sh));
              const uint32_t a2 = mxf_b2u(__hmul2(mxf_u2b(mxf_pl(qj << 8)), sl));
              const uint32_t a3 = mxf_b2u(__hmul2(mxf_u2b(mxf_pl(qj)), sh));
              mxf_mma_bf16(acc[u][j], a0, a1, a2, a3, cur.x[i][0], cur.x[i][1]);
            }
          }
        }
      }
    } else {
      uint32_t xb[CR][2];
#pragma unroll
      for (int i = 0; i < CR; ++i) {
        xb[i][0] = mxf_b2u(__hmul2(mxf_u2b(cur.x[i][0]), mxf_u2b(kMxfXPre)));
        xb[i][1] = mxf_b2u(__hmul2(mxf_u2b(cur.x[i][1]), mxf_u2b(kMxfXPre)));
      }
#pragma unroll
      for (int gi = 0; gi < CR / 2; ++gi) {
#pragma unroll
        for (int u = 0; u < TW; ++u) {
          const uint32_t w0 = cur.s[gi][u].x;
          const uint32_t w1 = cur.s[gi][u].y;
          float flo[4], fhi[4];
          flo[0] = __uint_as_float((w0 << 23) & 0x7F800000u);
          fhi[0] = __uint_as_float((w0 << 7) & 0x7F800000u);
          flo[1] = __uint_as_float((w0 << 15) & 0x7F800000u);
          fhi[1] = __uint_as_float((w0 >> 1) & 0x7F800000u);
          flo[2] = __uint_as_float((w1 << 23) & 0x7F800000u);
          fhi[2] = __uint_as_float((w1 << 7) & 0x7F800000u);
          flo[3] = __uint_as_float((w1 << 15) & 0x7F800000u);
          fhi[3] = __uint_as_float((w1 >> 1) & 0x7F800000u);
          const int i0 = gi * 2;
          const int i1 = gi * 2 + 1;
          const int4 wv0 = cs[(i0 * TW + u) * 32];
          const int4 wv1 = cs[(i1 * TW + u) * 32];
          const uint32_t* q0 = reinterpret_cast<const uint32_t*>(&wv0);
          const uint32_t* q1 = reinterpret_cast<const uint32_t*>(&wv1);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float t[4];
            uint32_t a0, a1, a2, a3;
            mxf_deq_raw_dq2(q0[j], a0, a1, a2, a3);
            mxf_mma_bf16_z(t, a0, a1, a2, a3, xb[i0][0], xb[i0][1]);
            mxf_deq_raw_dq2(q1[j], a0, a1, a2, a3);
            mxf_mma_bf16(t, a0, a1, a2, a3, xb[i1][0], xb[i1][1]);
            acc[u][j][0] = fmaf(t[0], flo[j], acc[u][j][0]);
            acc[u][j][1] = fmaf(t[1], flo[j], acc[u][j][1]);
            acc[u][j][2] = fmaf(t[2], fhi[j], acc[u][j][2]);
            acc[u][j][3] = fmaf(t[3], fhi[j], acc[u][j][3]);
          }
        }
      }
    }
    if (++c_ch == CH) {
      epilogue(c_item);
      c_ch = 0;
      c_item = l_item;
    }
    cur = nxt;
    par ^= 1;
  }
  mxf_cp_wait0();
}

template <int KS>
__global__ __launch_bounds__(256, 4) void mxfp4_marlin_fast_ksum_kernel(
    const float* __restrict__ part, int n_slots, int n_cols,
    __nv_bfloat16* __restrict__ y) {
  const int slot = static_cast<int>(blockIdx.x);
  const int64_t row = static_cast<int64_t>(n_slots) * n_cols;
  for (int n = static_cast<int>(threadIdx.x); n < n_cols; n += blockDim.x) {
    float a = 0.0f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      a += part[ks * row + static_cast<int64_t>(slot) * n_cols + n];
    }
    y[static_cast<int64_t>(slot) * n_cols + n] = __float2bfloat16(a);
  }
}

template <int DQ, int R, int CR, int TW, int KK, int NN, bool W13>
OnecatStatus launch_mxfp4_marlin(const OnecatMoeMxfp4MarlinDesc* desc, int dev,
                                 cudaStream_t cu_stream) {
  constexpr int T = kMxfWarps * 32;
  constexpr int SMEM = kMxfWarps * 2 * CR * TW * 32 * static_cast<int>(sizeof(int4));
  constexpr int KS = KK / 16 / R;
  constexpr int TG = NN / 64 / TW;
  auto kern = mxfp4_marlin_fast_gemm_kernel<DQ, R, CR, TW, KK, NN, W13>;

  static std::atomic<int> cached_occ[32];
  int occ = (dev >= 0 && dev < 32)
                ? cached_occ[dev].load(std::memory_order_relaxed)
                : 0;
  if (occ <= 0) {
    ONECAT_CUDA_CHECK(cudaFuncSetAttribute(
        kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int n_act = 0;
    ONECAT_CUDA_CHECK(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n_act, kern, T, SMEM));
    occ = (n_act > 0) ? n_act : 1;
    if (dev >= 0 && dev < 32) {
      cached_occ[dev].store(occ, std::memory_order_relaxed);
    }
  }

  int sms = 108;
  (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const int cap = desc->cfg >> 4;
  const int64_t a_stride =
      (desc->input_row_stride > 0) ? desc->input_row_stride : KK;
  const int64_t max_blk = std::min<int64_t>(desc->sorted_len / 8, desc->num_slots);
  const int64_t max_items = max_blk * KS * TG;
  const int64_t grid = std::min<int64_t>(
      (max_items + kMxfWarps - 1) / kMxfWarps,
      static_cast<int64_t>(sms) * ((cap > 0) ? std::min(cap, occ) : occ));
  if (grid > 0) {
    kern<<<static_cast<unsigned int>(grid), T, SMEM, cu_stream>>>(
        static_cast<const __nv_bfloat16*>(desc->input_bf16), a_stride,
        static_cast<const int4*>(desc->weight_marlin),
        static_cast<const uint8_t*>(desc->scales_e8m0), desc->sorted_token_ids,
        desc->expert_ids, desc->num_tokens_post_padded, desc->topk_weights,
        desc->top_k, desc->num_slots, desc->work_counters + (W13 ? 0 : 1),
        desc->work_counters + (W13 ? 1 : 0),
        W13 ? static_cast<float*>(desc->output) : nullptr,
        W13 ? nullptr : static_cast<__nv_bfloat16*>(desc->output));
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_moe_mxfp4_marlin_gemm");
}

}  // namespace

extern "C" {

OnecatStatus onecat_moe_mxfp4_marlin_gemm(OnecatSession sess,
                                          const OnecatMoeMxfp4MarlinDesc* desc,
                                          OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_moe_mxfp4_marlin_gemm: desc is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_slots == 0) return ONECAT_OK;
  if (!desc->input_bf16 || !desc->weight_marlin || !desc->scales_e8m0 ||
      !desc->sorted_token_ids || !desc->expert_ids ||
      !desc->num_tokens_post_padded || !desc->topk_weights ||
      !desc->work_counters || !desc->output || desc->top_k < 1 ||
      desc->num_slots < 0 || desc->sorted_len < 0 || desc->dequant_mode < 0 ||
      desc->dequant_mode > 3) {
    onecat::detail::set_last_error("onecat_moe_mxfp4_marlin_gemm: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t a_stride =
      (desc->input_row_stride > 0) ? desc->input_row_stride : desc->k;
  if ((a_stride & 1) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_marlin_gemm: input_row_stride must be even");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int cfg_low = desc->cfg & 15;
  const bool use_dq0 = (desc->dequant_mode == 0);

#define ONECAT_MXF_CASE(WW, KK, NN, KSV, R, CFG, CR, TW)                  \
  if (desc->is_w13 == (WW) && desc->k == (KK) && desc->n == (NN) &&       \
      desc->k_split == (KSV) && cfg_low == (CFG)) {                       \
    if (use_dq0) {                                                        \
      return launch_mxfp4_marlin<0, R, CR, TW, KK, NN, WW>(desc, dev,     \
                                                           cu_stream);    \
    }                                                                     \
    return launch_mxfp4_marlin<2, R, CR, TW, KK, NN, WW>(desc, dev,       \
                                                         cu_stream);      \
  }
  // TP=3 w13 (K=5120, N=1536, KS=4/8) & w2 (K=768, N=5120, KS=1)
  ONECAT_MXF_CASE(true, 5120, 1536, 4, 80, 0, 4, 1)
  ONECAT_MXF_CASE(true, 5120, 1536, 4, 80, 1, 4, 2)
  ONECAT_MXF_CASE(true, 5120, 1536, 4, 80, 2, 8, 1)
  ONECAT_MXF_CASE(true, 5120, 1536, 4, 80, 3, 2, 1)
  ONECAT_MXF_CASE(true, 5120, 1536, 4, 80, 4, 16, 1)
  ONECAT_MXF_CASE(true, 5120, 1536, 4, 80, 5, 8, 2)
  ONECAT_MXF_CASE(true, 5120, 1536, 8, 40, 0, 4, 1)
  ONECAT_MXF_CASE(true, 5120, 1536, 8, 40, 1, 4, 2)
  ONECAT_MXF_CASE(true, 5120, 1536, 8, 40, 2, 8, 1)
  ONECAT_MXF_CASE(true, 5120, 1536, 8, 40, 3, 2, 1)
  ONECAT_MXF_CASE(true, 5120, 1536, 8, 40, 5, 8, 2)
  ONECAT_MXF_CASE(false, 768, 5120, 1, 48, 0, 4, 1)
  ONECAT_MXF_CASE(false, 768, 5120, 1, 48, 1, 4, 2)
  ONECAT_MXF_CASE(false, 768, 5120, 1, 48, 2, 8, 1)
  ONECAT_MXF_CASE(false, 768, 5120, 1, 48, 3, 2, 1)
  ONECAT_MXF_CASE(false, 768, 5120, 1, 48, 4, 16, 1)
  ONECAT_MXF_CASE(false, 768, 5120, 1, 48, 5, 8, 2)
  // TP=4 w13 (K=5120, N=1152, KS=4/8) & w2 (K=576, N=5120, KS=1)
  ONECAT_MXF_CASE(true, 5120, 1152, 4, 80, 0, 4, 1)
  ONECAT_MXF_CASE(true, 5120, 1152, 4, 80, 1, 4, 2)
  ONECAT_MXF_CASE(true, 5120, 1152, 4, 80, 2, 8, 1)
  ONECAT_MXF_CASE(true, 5120, 1152, 4, 80, 3, 2, 1)
  ONECAT_MXF_CASE(true, 5120, 1152, 4, 80, 4, 16, 1)
  ONECAT_MXF_CASE(true, 5120, 1152, 4, 80, 5, 8, 2)
  ONECAT_MXF_CASE(true, 5120, 1152, 8, 40, 0, 4, 1)
  ONECAT_MXF_CASE(true, 5120, 1152, 8, 40, 1, 4, 2)
  ONECAT_MXF_CASE(true, 5120, 1152, 8, 40, 2, 8, 1)
  ONECAT_MXF_CASE(true, 5120, 1152, 8, 40, 3, 2, 1)
  ONECAT_MXF_CASE(true, 5120, 1152, 8, 40, 5, 8, 2)
  ONECAT_MXF_CASE(false, 576, 5120, 1, 36, 0, 4, 1)
  ONECAT_MXF_CASE(false, 576, 5120, 1, 36, 1, 4, 2)
  ONECAT_MXF_CASE(false, 576, 5120, 1, 36, 3, 2, 1)
  ONECAT_MXF_CASE(false, 576, 5120, 1, 36, 6, 6, 1)
#undef ONECAT_MXF_CASE

  onecat::detail::set_last_error(
      "onecat_moe_mxfp4_marlin_gemm: unsupported shape/cfg (w13=%d K=%d N=%d "
      "ks=%d cfg=%d)",
      desc->is_w13 ? 1 : 0, desc->k, desc->n, desc->k_split, cfg_low);
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_moe_mxfp4_marlin_ksum(const float* partials_fp32,
                                          void* out_bf16, int32_t k_split,
                                          int32_t num_slots, int32_t n,
                                          OnecatStream stream) {
  if (num_slots <= 0 || n <= 0) return ONECAT_OK;
  if (!partials_fp32 || !out_bf16) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_marlin_ksum: null buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (k_split == 4) {
    mxfp4_marlin_fast_ksum_kernel<4>
        <<<static_cast<unsigned int>(num_slots), 256, 0, cu_stream>>>(
            partials_fp32, num_slots, n,
            static_cast<__nv_bfloat16*>(out_bf16));
  } else if (k_split == 8) {
    mxfp4_marlin_fast_ksum_kernel<8>
        <<<static_cast<unsigned int>(num_slots), 256, 0, cu_stream>>>(
            partials_fp32, num_slots, n,
            static_cast<__nv_bfloat16*>(out_bf16));
  } else {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_marlin_ksum: k_split must be 4 or 8 (got %d)",
        k_split);
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_moe_mxfp4_marlin_ksum");
}

}  // extern "C"
