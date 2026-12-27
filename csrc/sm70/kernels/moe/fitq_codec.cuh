// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ codes with SM70 kernels (1.0: t2..t4, 2.0: fq2, fq2p5, fq3) and
// Sylvester Hadamard transforms (H128..H1024). Pure SM70 CUDA.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#pragma once

#include "fitq_common.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::fitq {

// How a code turns the state of its shift register into four weights.
enum class Word { kSyAv, kQ2, kQ3 };

// A tile is a ring of 64 steps: `CoarseWords` words with S new bits per step, then FineBits more
// bits for every weight, each worth Delta.
template <Word W, int L, int S, int CoarseWords, int FineBits, int Delta, int Centre256>
struct CodeOf {
  static constexpr Word kWord = W;
  static constexpr int kL = L;  // bits of a state
  static constexpr int kS = S;
  static constexpr int kWC = CoarseWords;
  static constexpr int kF = FineBits;
  static constexpr int kDelta = Delta;
  static constexpr int kW = CoarseWords + 8 * FineBits;
  static constexpr float kCentre = Centre256 / 256.0f;
  static_assert(CoarseWords == 2 * S);
};

template <Code C>
struct CodeSpec;
template <>
struct CodeSpec<Code::kT2> : CodeOf<Word::kSyAv, 32, 8, 16, 0, 0, 32347> {};
template <>
struct CodeSpec<Code::kT2p5> : CodeOf<Word::kSyAv, 32, 10, 20, 0, 0, 32347> {};
template <>
struct CodeSpec<Code::kT3> : CodeOf<Word::kSyAv, 32, 12, 24, 0, 0, 32347> {};
template <>
struct CodeSpec<Code::kT3p5> : CodeOf<Word::kQ2, 24, 6, 12, 2, 4, 5376> {};
template <>
struct CodeSpec<Code::kT4> : CodeOf<Word::kQ3, 32, 8, 16, 2, 4, 7296> {};
template <>
struct CodeSpec<Code::kFq2> : CodeOf<Word::kQ3, 32, 8, 16, 0, 0, 5760> {};
template <>
struct CodeSpec<Code::kFq2p5> : CodeOf<Word::kQ3, 32, 10, 20, 0, 0, 5760> {};
template <>
struct CodeSpec<Code::kFq3> : CodeOf<Word::kQ2, 32, 8, 16, 1, 8, 4864> {};

// The centre of a FITQ 2.0 code, which is also the largest distance of its weights from it.
__device__ __forceinline__ float centre_of(Code code) {
  switch (code) {
    case Code::kFq2: return CodeSpec<Code::kFq2>::kCentre;
    case Code::kFq2p5: return CodeSpec<Code::kFq2p5>::kCentre;
    case Code::kFq3: return CodeSpec<Code::kFq3>::kCentre;
    case Code::kT3p5: return CodeSpec<Code::kT3p5>::kCentre;
    default: return CodeSpec<Code::kT4>::kCentre;
  }
}

__device__ __forceinline__ constexpr uint32_t syav_k(int phase) {
  return phase == 0   ? 0x229C08B7u
         : phase == 1 ? 0x1721C301u
         : phase == 2 ? 0x1CBE79B1u
                      : 0xEF93FDEDu;
}

__device__ __forceinline__ uint32_t syav_word(uint32_t state, uint32_t k) {
  const uint32_t r1 = state * k;
  return (r1 & 0x87878787u) * 0x11u + r1;
}

__device__ __forceinline__ constexpr uint32_t split_k0(int phase) {
  return phase == 0   ? 0xA4B0A0D3u
         : phase == 1 ? 0x56A38BFBu
         : phase == 2 ? 0x67BC822Du
                      : 0xED744423u;
}

__device__ __forceinline__ constexpr uint32_t split_k1(int phase) {
  return phase == 0   ? 0xCA260199u
         : phase == 1 ? 0xE0A3BAE7u
         : phase == 2 ? 0x30541CA5u
                      : 0x6764AA37u;
}

__device__ __forceinline__ float svh_out_sign(__half h) {
  return (__half_as_ushort(h) & 0x8000u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float svh_out_sign_f(float f) {
  return copysignf(1.0f, f);
}

template <int Block>
__host__ __device__ constexpr float hadamard_scale() {
  if constexpr (Block == 128) return 0.08838834764831845f;
  else if constexpr (Block == 256) return 0.0625f;
  else if constexpr (Block == 512) return 0.04419417382415922f;
  else {
    static_assert(Block == 1024, "supported Hadamard blocks: 128..1024");
    return 0.03125f;
  }
}

__device__ __forceinline__ void hadamard128_warp(float (&v)[4], int lane) {
#pragma unroll
  for (int distance = 1; distance < 32; distance <<= 1) {
    const bool upper = (lane & distance) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], distance);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
#pragma unroll
  for (int distance = 1; distance < 4; distance <<= 1) {
    float next[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = v[i ^ distance];
      next[i] =
          (i & distance) ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = next[i];
  }
  constexpr float kScale = hadamard_scale<128>();
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], kScale);
}

__device__ __forceinline__ void h128_register_stage(float (&v)[16],
                                                    int distance) {
  float next[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float other = v[i ^ distance];
    next[i] = (i & distance) ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = next[i];
}

__device__ __forceinline__ void hadamard128_group_unscaled(float (&v)[16],
                                                           int lane) {
  h128_register_stage(v, 1);
  h128_register_stage(v, 2);
  h128_register_stage(v, 4);
#pragma unroll
  for (int d = 1; d < 8; d <<= 1) {
    const bool upper = (lane & d) != 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], d);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
  h128_register_stage(v, 8);
}

__device__ __forceinline__ void hadamard128_group(float (&v)[16], int lane) {
  hadamard128_group_unscaled(v, lane);
  constexpr float kScale = hadamard_scale<128>();
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(v[i], kScale);
}

template <int RotIn, int kBlockWarps>
__device__ __forceinline__ void hadamard_rot_in_block(
    float (&v)[16], int lane, int warp,
    float (&h512_smem)[RotIn == 1024 ? kBlockWarps : 1]
                      [RotIn == 1024 ? 16 : 1]
                      [RotIn == 1024 ? 32 : 1]) {
  static_assert(RotIn == 128 || RotIn == 256 || RotIn == 512 || RotIn == 1024,
                "RotIn must be 128, 256, 512, or 1024");
  static_assert(RotIn < 1024 || (kBlockWarps % 2 == 0),
                "RotIn=1024 pairs adjacent 512-column warps");
  hadamard128_group_unscaled(v, lane);
  if constexpr (RotIn >= 256) {
    const bool upper = (lane & 8) != 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], 8);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
  if constexpr (RotIn >= 512) {
    const bool upper = (lane & 16) != 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], 16);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
  if constexpr (RotIn == 1024) {
#pragma unroll
    for (int i = 0; i < 16; ++i) h512_smem[warp][i][lane] = v[i];
    __syncthreads();
    const bool upper = (warp & 1) != 0;
    const int peer = warp ^ 1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = h512_smem[peer][i][lane];
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
  constexpr float kScale = hadamard_scale<RotIn>();
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(v[i], kScale);
}

}  // namespace onecat::fitq
