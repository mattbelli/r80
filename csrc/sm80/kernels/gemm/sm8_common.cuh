// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — SM80 sign-magnitude INT8 (SM8) device primitives shared by the
// LM head and the multi-projection linear: async copy, ldmatrix, m16n8k16, unpack.
//
// Packed layout, one 64-row tile (rows = output features) x 16 inputs:
//   uint4 w[k/16][n], tile t at [t * 64]; lane L owns uint4 2L (rows 0-31) and
//   2L+1 (rows 32-63). Word 2*jj+half holds row g + 16*jj + 8*half at inputs
//   {2c, 2c+8, 2c+1, 2c+9} with g = L >> 2, c = L & 3.
//   FP16 scales: uint4 s[groups][n/8], element (2*jj+half) of [t * 8 + g].
// SM8-G128 pack files (gemm_sm8_multi) use the same order, but store the sign of
// byte b in byte (b + 1) % 4. One mask then leaves two raw FP16 values equal to
// +-mag * 2^-24, which the tensor cores multiply exactly as subnormals.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::sm8 {

__device__ __forceinline__ uint32_t sm8_lop3_or_and(uint32_t a, uint32_t m,
                                                    uint32_t b) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(a), "r"(m), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t sm8_hfma2u(uint32_t a, uint32_t b,
                                               uint32_t c) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

__device__ __forceinline__ uint32_t sm8_hfma2u_fp16(uint32_t a, uint32_t b,
                                                    uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

__device__ __forceinline__ void sm8_mma_bf16(float* c, uint32_t a0, uint32_t a1,
                                             uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sm8_mma_fp16(float* c, uint32_t a0, uint32_t a1,
                                             uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sm8_cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst),
               "l"(src)
               : "memory");
}

__device__ __forceinline__ void sm8_cp8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst),
               "l"(src)
               : "memory");
}

__device__ __forceinline__ void sm8_cp16z(uint32_t dst, const void* src,
                                          int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst),
               "l"(src), "r"(n)
               : "memory");
}

__device__ __forceinline__ void sm8_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void sm8_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void sm8_ldsm4(uint32_t addr, uint32_t* d) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(addr)
      : "memory");
}

constexpr float kSm8Unit = 16777216.0f;  // 2^24: undoes the subnormal weight scale

__device__ __forceinline__ uint32_t sm8_rot8(uint32_t q) {
  return __funnelshift_l(q, q, 24);
}

// Bytes 0 and 2 of a pack-file word; sm8_rot8 first gives bytes 1 and 3.
__device__ __forceinline__ uint32_t sm8_raw_pair(uint32_t q) {
  return q & 0x807F807Fu;
}

__device__ __forceinline__ uint32_t sm8_lo_to_bf162(uint32_t q) {
  const uint32_t sgn = (q << 8) & 0x80008000u;
  const uint32_t v = sm8_lop3_or_and(q, 0x007F007Fu, sgn | 0x43004300u);
  return sm8_hfma2u(v, 0x3F803F80u, sgn ^ 0xC300C300u);
}

__device__ __forceinline__ uint32_t sm8_hi_to_bf162(uint32_t q) {
  const uint32_t sgn = q & 0x80008000u;
  const uint32_t v = sm8_lop3_or_and(q >> 8, 0x007F007Fu, sgn | 0x43004300u);
  return sm8_hfma2u(v, 0x3F803F80u, sgn ^ 0xC300C300u);
}

// IEEE-754 binary16 exact sign-magnitude INT8 -> FP16x2:
// 0x6400 = +1024.0 (exp=25, bias=15 -> 2^10, ULP=1.0), 0x3C00 = +1.0,
// 0xE400 = -1024.0 -> +-(1024 + mag) -+ 1024 = +-mag exact for all 0..127.
__device__ __forceinline__ uint32_t sm8_lo_to_fp162(uint32_t q) {
  const uint32_t sgn = (q << 8) & 0x80008000u;
  const uint32_t v = sm8_lop3_or_and(q, 0x007F007Fu, sgn | 0x64006400u);
  return sm8_hfma2u_fp16(v, 0x3C003C00u, sgn ^ 0xE400E400u);
}

__device__ __forceinline__ uint32_t sm8_hi_to_fp162(uint32_t q) {
  const uint32_t sgn = q & 0x80008000u;
  const uint32_t v = sm8_lop3_or_and(q >> 8, 0x007F007Fu, sgn | 0x64006400u);
  return sm8_hfma2u_fp16(v, 0x3C003C00u, sgn ^ 0xE400E400u);
}

}  // namespace onecat::sm8
