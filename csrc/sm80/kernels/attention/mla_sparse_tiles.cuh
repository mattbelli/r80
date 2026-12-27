// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — One small matrix per head on SM80 with mma.m16n8k16: 16 outputs x 16 inputs per MMA, 8 tokens.
// In an MMA a lane has the operand rows or columns g and g + 8 and the places 2t, 2t + 1, 2t + 8, 2t + 9 of
// their 16 inner values, with g = lane / 4 and t = lane % 4. The inner values may come in any order.
#pragma once

#include "../common/sm80_mma_compat.cuh"

namespace onecat::mla_sparse {

using onecat::sm80::mma_m16n8k16_f16_f32;

constexpr int kTileOut = 16;
constexpr int kTileIn = 16;

// Output and input of value i (0..7) in the 16 weight bytes of a lane, in the order of the A operand.
__device__ __forceinline__ int2 tile_place(int lane, int i) {
  return make_int2((lane >> 2) + 8 * ((i >> 1) & 1), 2 * (lane & 3) + 8 * (i >> 2) + (i & 1));
}

// The 16 bytes that a lane loads at once are its values of two tiles next to each other, in 8 bits: in each half sign and
// magnitude of the first one in the bits 15 and 6..0, of the second one in the bits 14 and 13..7. Read as FP16, a
// magnitude of one is 2^-24.
constexpr int kPieceIn = 2 * kTileIn;
constexpr float kMagnitudesPerOne = 16777216.0f;

__device__ __forceinline__ uint32_t two_places(int value, int tile) {
  const uint32_t negative = value < 0 ? 1u : 0u, magnitude = static_cast<uint32_t>(abs(value));
  return tile == 0 ? negative << 15 | magnitude : negative << 14 | magnitude << 7;
}

__device__ __forceinline__ uint4 first_tile(uint4 w) {
  constexpr uint32_t kAll = 0x807F807Fu;
  return make_uint4(w.x & kAll, w.y & kAll, w.z & kAll, w.w & kAll);
}

__device__ __forceinline__ uint4 second_tile(uint4 w) {
  constexpr uint32_t kSigns = 0x80008000u, kAll = 0x807F807Fu;
  const auto one = [](uint32_t v) { return (((v << 1) & kSigns) | ((v >> 7) & ~kSigns)) & kAll; };
  return make_uint4(one(w.x), one(w.y), one(w.z), one(w.w));
}

// 4 inputs of a token, to where the lanes with its column read them: [piece][lane] {inputs 2t.., inputs 2t + 8..}.
__device__ __forceinline__ void store_token_piece(uint2* x, int token, int in4, uint2 v) {
  uint32_t* at = reinterpret_cast<uint32_t*>(x + (in4 >> 2) * 32 + 4 * token + 2 * (in4 & 1)) + ((in4 >> 1) & 1);
  at[0] = v.x;
  at[2] = v.y;
}

// Outputs g and g + 8, tokens 2t and 2t + 1 of each group.
template <int kGroups>
struct LinearOutput {
  float c[kGroups][4];

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int i = 0; i < 4 * kGroups; ++i) c[i >> 2][i & 3] = 0.0f;
  }

  __device__ __forceinline__ void add(uint4 w, const uint2* x, int in_dim, int piece, int lane) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const uint4 a = tile == 0 ? first_tile(w) : second_tile(w);
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        const uint2 b = x[g * in_dim * 2 + (2 * piece + tile) * 32 + lane];
        mma_m16n8k16_f16_f32(c[g][0], c[g][1], c[g][2], c[g][3], a.x, a.y, a.z, a.w, b.x, b.y, c[g][0], c[g][1],
                             c[g][2], c[g][3]);
      }
    }
  }

  // The first of a lane's two outputs, and how far behind it the other one is.
  __device__ __forceinline__ static int first_out(int lane) { return lane >> 2; }
  static constexpr int kOutStep = 8;

  // `scale` belongs to the two outputs.
  template <class Write>
  __device__ __forceinline__ void each(Write&& write, int lane, const float (&scale)[2]) const {
#pragma unroll
    for (int i = 0; i < 4 * kGroups; ++i) {
      const int second = (i >> 1) & 1;
      write(8 * (i >> 2) + 2 * (lane & 3) + (i & 1), first_out(lane) + kOutStep * second, c[i >> 2][i & 3] * scale[second]);
    }
  }
};

}  // namespace onecat::mla_sparse
