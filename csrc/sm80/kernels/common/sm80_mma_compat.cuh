// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Ampere SM80 TensorCore & Volta m8n8k4 Compatibility Primitives.
//
// Provides:
//   1. Native Ampere sm_80 TensorCore MMA primitives (`m16n8k16` FP16/BF16,
//      `m16n8k32` u8x8/s8x8 IMMA for FITQ, `ldmatrix`, `cp.async.cg`).
//   2. Ultra-lean half-row atomic inline-PTX, zero-spill (`lmem == 0B`)
//      warp-convergent quadpair replacements for Volta-only
//      `mma.sync.aligned.m8n8k4.{rc,rr,cr}` pinning only 4 accumulators + 2
//      inputs + 5 scratch regs per atomic block.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat {
namespace sm80 {

// ============================================================================
// 1. Native Ampere SM80 TensorCore & Async Copy Primitives
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
    float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1),
        "f"(c2), "f"(c3));
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2;
  (void)a3; (void)b0; (void)b1; (void)c0; (void)c1; (void)c2; (void)c3;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float c0, float c1,
    float c2, float c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1),
        "f"(c2), "f"(c3));
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2;
  (void)a3; (void)b0; (void)b1; (void)c0; (void)c1; (void)c2; (void)c3;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_u8_s8_s32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, uint32_t a0,
    uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, int32_t c0,
    int32_t c1, int32_t c2, int32_t c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1),
        "r"(c2), "r"(c3));
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2;
  (void)a3; (void)b0; (void)b1; (void)c0; (void)c1; (void)c2; (void)c3;
#endif
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr,
                                               const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr)
               : "memory");
#else
  (void)smem_addr; (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1,
                                            uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(smem_addr));
#else
  (void)r0; (void)r1; (void)smem_addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1,
                                            uint32_t& r2, uint32_t& r3,
                                            uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1,
                                                  uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
      : "=r"(r0), "=r"(r1)
      : "r"(smem_addr));
#else
  (void)r0; (void)r1; (void)smem_addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1,
                                                  uint32_t& r2, uint32_t& r3,
                                                  uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_addr;
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#else
  (void)smem_ptr;
  return 0u;
#endif
}

// 4-lane (t = lane & 3) in-register 4x4 uint32 transpose (4 shfl_xor, 0 SMEM).
// Before: lane t holds (M[t,0], M[t,1], M[t,2], M[t,3]).
// After : lane t holds (M[0,t], M[1,t], M[2,t], M[3,t]).
__device__ __forceinline__ void transpose_4x4_u32(uint32_t& x0, uint32_t& x1,
                                                  uint32_t& x2, uint32_t& x3,
                                                  int lane) {
  const bool odd = (lane & 1) != 0;
  const uint32_t s0 = odd ? x0 : x1;
  const uint32_t s1 = odd ? x2 : x3;
  const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
  const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
  const uint32_t r0 = odd ? p0 : x0;
  const uint32_t r1 = odd ? x1 : p0;
  const uint32_t r2 = odd ? p1 : x2;
  const uint32_t r3 = odd ? x3 : p1;

  const bool hi = (lane & 2) != 0;
  const uint32_t u0 = hi ? r0 : r2;
  const uint32_t u1 = hi ? r1 : r3;
  const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 2);
  const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 2);
  x0 = hi ? q0 : r0;
  x1 = hi ? q1 : r1;
  x2 = hi ? r2 : q0;
  x3 = hi ? r3 : q1;
}

// Maps native Ampere lane = 4*g + t (g in 0..7, t in 0..3) to the QPN8/QPN2
// lane holding column `t*8 + g` (exact bijection of 0..31 -> 100% coalesced).
__host__ __device__ __forceinline__ int qpn_lane_for_m16n8k16(int lane) {
  const int g = lane >> 2;
  const int t = lane & 3;
  return (t << 2) | (g & 3) | ((g & 4) << 2);
}

// Convert transposed 2x m16n8k16 accumulator D[32,8] = B[32,K] @ A[8,K]^T
//   (lane = 4*g + t: d0..d7 = C[2t+{0,1}, g+{0,8,16,24}])
// into Volta MmaTile8x32 / MmaAcc8 register layout (v0..v7) and accumulate:
//   v_i += C_volta_i (zero SMEM, 20 shfls amortized over full K-loop).
__device__ __forceinline__ void sm80_8x32_add_to_volta_acc(
    float d0, float d1, float d2, float d3, float d4, float d5, float d6,
    float d7, float& v0, float& v1, float& v2, float& v3, float& v4, float& v5,
    float& v6, float& v7, int lane) {
  // Stage 1: swap slot bit 0 (p) with lane bit 2 (g0)
  const bool b0 = (lane & 4) != 0;
  const float p0 = __shfl_xor_sync(0xFFFFFFFFu, b0 ? d0 : d1, 4);
  const float p1 = __shfl_xor_sync(0xFFFFFFFFu, b0 ? d2 : d3, 4);
  const float p2 = __shfl_xor_sync(0xFFFFFFFFu, b0 ? d4 : d5, 4);
  const float p3 = __shfl_xor_sync(0xFFFFFFFFu, b0 ? d6 : d7, 4);
  const float y0 = b0 ? p0 : d0;
  const float y1 = b0 ? d1 : p0;
  const float y2 = b0 ? p1 : d2;
  const float y3 = b0 ? d3 : p1;
  const float y4 = b0 ? p2 : d4;
  const float y5 = b0 ? d5 : p2;
  const float y6 = b0 ? p3 : d6;
  const float y7 = b0 ? d7 : p3;

  // Stage 2: swap slot bit 1 (q0) with lane bit 0 (t0)
  const bool b1 = (lane & 1) != 0;
  const float q0 = __shfl_xor_sync(0xFFFFFFFFu, b1 ? y0 : y2, 1);
  const float q1 = __shfl_xor_sync(0xFFFFFFFFu, b1 ? y1 : y3, 1);
  const float q2 = __shfl_xor_sync(0xFFFFFFFFu, b1 ? y4 : y6, 1);
  const float q3 = __shfl_xor_sync(0xFFFFFFFFu, b1 ? y5 : y7, 1);
  const float z0 = b1 ? q0 : y0;
  const float z1 = b1 ? q1 : y1;
  const float z2 = b1 ? y2 : q0;
  const float z3 = b1 ? y3 : q1;
  const float z4 = b1 ? q2 : y4;
  const float z5 = b1 ? q3 : y5;
  const float z6 = b1 ? y6 : q2;
  const float z7 = b1 ? y7 : q3;

  // Stage 3: swap slot bit 2 (q1) with lane bit 4 (g2)
  const bool b2 = (lane & 16) != 0;
  const float r0 = __shfl_xor_sync(0xFFFFFFFFu, b2 ? z0 : z4, 16);
  const float r1 = __shfl_xor_sync(0xFFFFFFFFu, b2 ? z1 : z5, 16);
  const float r2 = __shfl_xor_sync(0xFFFFFFFFu, b2 ? z2 : z6, 16);
  const float r3 = __shfl_xor_sync(0xFFFFFFFFu, b2 ? z3 : z7, 16);
  const float w0 = b2 ? r0 : z0;
  const float w1 = b2 ? r1 : z1;
  const float w2 = b2 ? r2 : z2;
  const float w3 = b2 ? r3 : z3;
  const float w4 = b2 ? z4 : r0;
  const float w5 = b2 ? z5 : r1;
  const float w6 = b2 ? z6 : r2;
  const float w7 = b2 ? z7 : r3;

  // Final lane bijection: dst=(r_hi,q1,q0,c_hi,r_lo) <- src=(q1,c_hi,r_lo,r_hi,q0)
  const int src = (((lane >> 3) & 1) << 4) | (((lane >> 1) & 1) << 3) |
                  ((lane & 1) << 2) | (((lane >> 4) & 1) << 1) |
                  ((lane >> 2) & 1);
  v0 += __shfl_sync(0xFFFFFFFFu, w0, src);
  v1 += __shfl_sync(0xFFFFFFFFu, w1, src);
  v2 += __shfl_sync(0xFFFFFFFFu, w2, src);
  v3 += __shfl_sync(0xFFFFFFFFu, w3, src);
  v4 += __shfl_sync(0xFFFFFFFFu, w4, src);
  v5 += __shfl_sync(0xFFFFFFFFu, w5, src);
  v6 += __shfl_sync(0xFFFFFFFFu, w6, src);
  v7 += __shfl_sync(0xFFFFFFFFu, w7, src);
}

// Native m16n8k16 step for 8x32x16 where each lane l=4*g+t holds 8 half2s
// (k=0..15) of B column `t*8+g` and A[g, 2t..+1] / A[g, 8+2t..+1] in (ab0, ab1).
__device__ __forceinline__ void sm80_mma_8x32x16_qpn(
    float& d0, float& d1, float& d2, float& d3, float& d4, float& d5, float& d6,
    float& d7, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    uint32_t w5, uint32_t w6, uint32_t w7, uint32_t ab0, uint32_t ab1,
    int lane) {
  transpose_4x4_u32(w0, w1, w2, w3, lane);
  transpose_4x4_u32(w4, w5, w6, w7, lane);
  mma_m16n8k16_f16_f32(d0, d1, d2, d3, w0, w1, w4, w5, ab0, ab1, d0, d1, d2,
                       d3);
  mma_m16n8k16_f16_f32(d4, d5, d6, d7, w2, w3, w6, w7, ab0, ab1, d4, d5, d6,
                       d7);
}

// ============================================================================
// 2. Ultra-Lean Half-Row Atomic Inline-PTX SM80 Replacements for Volta m8n8k4
//
// Splitting each m8n8k4 into 4-accumulator half-row k=2 blocks pins only 4
// accumulators + 2 inputs per asm block instead of 8 + 4, freeing registers
// in 512-thread and 255-reg kernels while keeping strict lmem == 0B.
// ============================================================================

#define ONECAT_SM80_RC_ONE(COL_OR, C_REG)                     \
  "mov.u32 _s, %%laneid;\n\t"                                 \
  "and.b32 _s, _s, 14;\n\t"                                   \
  COL_OR                                                      \
  "shfl.sync.idx.b32 _tb, %5, _s, 31, 0xffffffff;\n\t"        \
  "mov.b32 {_h0, _h1}, _ar;\n\t"                              \
  "cvt.f32.f16 _fa, _h0;\n\t"                                 \
  "mov.b32 {_h0, _h1}, _tb;\n\t"                              \
  "cvt.f32.f16 _fb, _h0;\n\t"                                 \
  "fma.rn.f32 " C_REG ", _fa, _fb, " C_REG ";\n\t"            \
  "cvt.f32.f16 _fb, _h1;\n\t"                                 \
  "mov.b32 {_h0, _h1}, _ar;\n\t"                              \
  "cvt.f32.f16 _fa, _h1;\n\t"                                 \
  "fma.rn.f32 " C_REG ", _fa, _fb, " C_REG ";\n\t"

template <bool IsR2>
__device__ __forceinline__ void mma_m8n8k4_rc_half(float& c0, float& c1,
                                                   float& c4, float& c5,
                                                   uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__)
  if constexpr (!IsR2) {
    asm volatile(
        "{\n\t"
        ".reg .u32 _s, _ar, _tb;\n\t"
        ".reg .b16 _h0, _h1;\n\t"
        ".reg .f32 _fa, _fb;\n\t"
        "mov.u32 _s, %%laneid;\n\t"
        "and.b32 _s, _s, 29;\n\t"
        "shfl.sync.idx.b32 _ar, %4, _s, 31, 0xffffffff;\n\t"
        ONECAT_SM80_RC_ONE("", "%0")
        ONECAT_SM80_RC_ONE("or.b32 _s, _s, 1;\n\t", "%1")
        ONECAT_SM80_RC_ONE("or.b32 _s, _s, 16;\n\t", "%2")
        ONECAT_SM80_RC_ONE("or.b32 _s, _s, 17;\n\t", "%3")
        "}\n"
        : "+f"(c0), "+f"(c1), "+f"(c4), "+f"(c5)
        : "r"(a), "r"(b));
  } else {
    asm volatile(
        "{\n\t"
        ".reg .u32 _s, _ar, _tb;\n\t"
        ".reg .b16 _h0, _h1;\n\t"
        ".reg .f32 _fa, _fb;\n\t"
        "mov.u32 _s, %%laneid;\n\t"
        "or.b32 _s, _s, 2;\n\t"
        "shfl.sync.idx.b32 _ar, %4, _s, 31, 0xffffffff;\n\t"
        ONECAT_SM80_RC_ONE("", "%0")
        ONECAT_SM80_RC_ONE("or.b32 _s, _s, 1;\n\t", "%1")
        ONECAT_SM80_RC_ONE("or.b32 _s, _s, 16;\n\t", "%2")
        ONECAT_SM80_RC_ONE("or.b32 _s, _s, 17;\n\t", "%3")
        "}\n"
        : "+f"(c0), "+f"(c1), "+f"(c4), "+f"(c5)
        : "r"(a), "r"(b));
  }
#else
  (void)c0; (void)c1; (void)c4; (void)c5; (void)a; (void)b;
#endif
}

__device__ __forceinline__ void mma_m8n8k4_rc(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  mma_m8n8k4_rc_half<false>(c0, c1, c4, c5, a0, b0);
  mma_m8n8k4_rc_half<true>(c2, c3, c6, c7, a0, b0);
  mma_m8n8k4_rc_half<false>(c0, c1, c4, c5, a1, b1);
  mma_m8n8k4_rc_half<true>(c2, c3, c6, c7, a1, b1);
}

#define ONECAT_SM80_BROW_HALF(K_STR, C_LO, C_HI)          \
  "mov.u32 _s, %%laneid;\n\t"                             \
  "and.b32 _s, _s, 12;\n\t"                               \
  "or.b32 _s, _s, " K_STR ";\n\t"                         \
  "shfl.sync.idx.b32 _t0, %5, _s, 31, 0xffffffff;\n\t"    \
  "shfl.sync.idx.b32 _t1, %6, _s, 31, 0xffffffff;\n\t"    \
  "selp.b32 _t0, _t1, _t0, _hic;\n\t"                     \
  "mov.b32 {_h0, _h1}, _t0;\n\t"                          \
  "cvt.f32.f16 _fb, _h0;\n\t"                             \
  "fma.rn.f32 " C_LO ", _fa, _fb, " C_LO ";\n\t"          \
  "cvt.f32.f16 _fb, _h1;\n\t"                             \
  "fma.rn.f32 " C_HI ", _fa, _fb, " C_HI ";\n\t"

#define ONECAT_SM80_RR_HALF(ROW_OP, K0, K0H, K1, K1H)          \
  asm volatile(                                                \
      "{\n\t"                                                  \
      ".reg .u32 _s, _ar, _t0, _t1;\n\t"                       \
      ".reg .pred _hic;\n\t"                                   \
      ".reg .b16 _h0, _h1;\n\t"                                \
      ".reg .f32 _fa, _fb;\n\t"                                \
      "mov.u32 _s, %%laneid;\n\t"                              \
      "and.b32 _t0, _s, 2;\n\t"                                \
      "setp.ne.u32 _hic, _t0, 0;\n\t"                          \
      ROW_OP                                                   \
      "shfl.sync.idx.b32 _ar, %4, _s, 31, 0xffffffff;\n\t"     \
      "mov.b32 {_h0, _h1}, _ar;\n\t"                           \
      "cvt.f32.f16 _fa, _h0;\n\t"                              \
      ONECAT_SM80_BROW_HALF(K0, "%0", "%1")                    \
      ONECAT_SM80_BROW_HALF(K0H, "%2", "%3")                   \
      "mov.b32 {_h0, _h1}, _ar;\n\t"                           \
      "cvt.f32.f16 _fa, _h1;\n\t"                              \
      ONECAT_SM80_BROW_HALF(K1, "%0", "%1")                    \
      ONECAT_SM80_BROW_HALF(K1H, "%2", "%3")                   \
      "}\n"                                                    \
      : "+f"(c0), "+f"(c1), "+f"(c4), "+f"(c5)                 \
      : "r"(a), "r"(b0), "r"(b1))

template <bool IsR2, bool IsHiK>
__device__ __forceinline__ void mma_m8n8k4_rr_half(float& c0, float& c1,
                                                   float& c4, float& c5,
                                                   uint32_t a, uint32_t b0,
                                                   uint32_t b1) {
#if defined(__CUDA_ARCH__)
  if constexpr (!IsR2 && !IsHiK) {
    ONECAT_SM80_RR_HALF("and.b32 _s, _s, 29;\n\t", "0", "16", "1", "17");
  } else if constexpr (IsR2 && !IsHiK) {
    ONECAT_SM80_RR_HALF("or.b32 _s, _s, 2;\n\t", "0", "16", "1", "17");
  } else if constexpr (!IsR2 && IsHiK) {
    ONECAT_SM80_RR_HALF("and.b32 _s, _s, 29;\n\t", "2", "18", "3", "19");
  } else {
    ONECAT_SM80_RR_HALF("or.b32 _s, _s, 2;\n\t", "2", "18", "3", "19");
  }
#else
  (void)c0; (void)c1; (void)c4; (void)c5; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m8n8k4_rr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  mma_m8n8k4_rr_half<false, false>(c0, c1, c4, c5, a0, b0, b1);
  mma_m8n8k4_rr_half<true, false>(c2, c3, c6, c7, a0, b0, b1);
  mma_m8n8k4_rr_half<false, true>(c0, c1, c4, c5, a1, b0, b1);
  mma_m8n8k4_rr_half<true, true>(c2, c3, c6, c7, a1, b0, b1);
}

#define ONECAT_SM80_CR_K(K_STR, K_HI_STR)                  \
  "mov.u32 _s, %%laneid;\n\t"                              \
  "and.b32 _s, _s, 28;\n\t"                                \
  "or.b32 _s, _s, " K_STR ";\n\t"                          \
  "shfl.sync.idx.b32 _t0, %4, _s, 31, 0xffffffff;\n\t"     \
  "mov.b32 {_h0, _h1}, _t0;\n\t"                           \
  "selp.b16 _h0, _h1, _h0, _oddr;\n\t"                     \
  "cvt.f32.f16 _fa, _h0;\n\t"                              \
  ONECAT_SM80_BROW_HALF(K_STR, "%0", "%1")                 \
  ONECAT_SM80_BROW_HALF(K_HI_STR, "%2", "%3")

__device__ __forceinline__ void mma_m8n8k4_cr_half(float& c0, float& c1,
                                                   float& c4, float& c5,
                                                   uint32_t a, uint32_t b0,
                                                   uint32_t b1) {
#if defined(__CUDA_ARCH__)
  asm volatile(
      "{\n\t"
      ".reg .u32 _s, _t0, _t1;\n\t"
      ".reg .pred _hic, _oddr;\n\t"
      ".reg .b16 _h0, _h1;\n\t"
      ".reg .f32 _fa, _fb;\n\t"
      "mov.u32 _s, %%laneid;\n\t"
      "and.b32 _t0, _s, 2;\n\t"
      "setp.ne.u32 _hic, _t0, 0;\n\t"
      "and.b32 _t0, _s, 1;\n\t"
      "setp.ne.u32 _oddr, _t0, 0;\n\t"
      ONECAT_SM80_CR_K("0", "16")
      ONECAT_SM80_CR_K("1", "17")
      ONECAT_SM80_CR_K("2", "18")
      ONECAT_SM80_CR_K("3", "19")
      "}\n"
      : "+f"(c0), "+f"(c1), "+f"(c4), "+f"(c5)
      : "r"(a), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c4; (void)c5; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m8n8k4_cr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  mma_m8n8k4_cr_half(c0, c1, c4, c5, a0, b0, b1);
  mma_m8n8k4_cr_half(c2, c3, c6, c7, a1, b0, b1);
}

#undef ONECAT_SM80_CR_K
#undef ONECAT_SM80_RR_HALF
#undef ONECAT_SM80_BROW_HALF
#undef ONECAT_SM80_RC_ONE

__device__ __forceinline__ void mma_m8n8k4_rc_arr(float c[8], uint32_t a0,
                                                  uint32_t a1, uint32_t b0,
                                                  uint32_t b1) {
  mma_m8n8k4_rc(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], a0, a1, b0, b1);
}

__device__ __forceinline__ void mma_m8n8k4_rr_arr(float c[8], uint32_t a0,
                                                  uint32_t a1, uint32_t b0,
                                                  uint32_t b1) {
  mma_m8n8k4_rr(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], a0, a1, b0, b1);
}

__device__ __forceinline__ void mma_m8n8k4_cr_arr(float c[8], uint32_t a0,
                                                  uint32_t a1, uint32_t b0,
                                                  uint32_t b1) {
  mma_m8n8k4_cr(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], a0, a1, b0, b1);
}

}  // namespace sm80
}  // namespace onecat
