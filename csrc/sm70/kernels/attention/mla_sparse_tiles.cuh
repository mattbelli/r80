// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — One small matrix per head on SM70 with mma.m8n8k4: 32 outputs x 8 inputs per pair of MMAs, 8 tokens.
// One instruction is four independent 8 x 8 x 4 products, one per quad = lane / 4 % 4. In its product a lane has
// row (operand A) or column (operand B) r = lane % 4 + 4 * (lane / 16) with all 4 inner values, and of the result
// the rows (lane & 1) + 2 * (e >> 1 & 1) + 4 * (lane / 16) and columns (lane & 2) + (e & 1) + 4 * (e >> 2), e = 0..7.
#pragma once

namespace onecat::mla_sparse {

__device__ __forceinline__ int in_quad(int lane) { return (lane & 3) + ((lane & 16) >> 2); }

constexpr int kTileOut = 32;
constexpr int kTileIn = 8;

// Output and input of value i (0..7) in the 16 weight bytes of a lane, in the order of the A operand.
__device__ __forceinline__ int2 tile_place(int lane, int i) {
  return make_int2(8 * ((lane >> 2) & 3) + in_quad(lane), i);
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

// 4 inputs of a token: [piece][token] {inputs 0..3, inputs 4..7}. The lanes of all quads read the same.
__device__ __forceinline__ void store_token_piece(uint2* x, int token, int in4, uint2 v) {
  x[(in4 >> 1) * 16 + 2 * token + (in4 & 1)] = v;
}

template <int kGroups>
struct LinearOutput {
  float c[kGroups][8];

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int i = 0; i < 8 * kGroups; ++i) c[i >> 3][i & 7] = 0.0f;
  }

  __device__ __forceinline__ void add(uint4 w, const uint2* x, int in_dim, int piece, int lane) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const uint4 a = tile == 0 ? first_tile(w) : second_tile(w);
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        const uint2* const at = x + g * in_dim * 2 + (2 * piece + tile) * 16 + 2 * in_quad(lane);
        const uint4 b = *reinterpret_cast<const uint4*>(at);
        mma(c[g], a.x, a.y, b.x, b.y);
        mma(c[g], a.z, a.w, b.z, b.w);
      }
    }
  }

  // The first of a lane's two outputs, and how far behind it the other one is.
  __device__ __forceinline__ static int first_out(int lane) {
    return 8 * ((lane >> 2) & 3) + (lane & 1) + 4 * (lane >> 4);
  }
  static constexpr int kOutStep = 2;

  // `scale` belongs to the two outputs.
  template <class Write>
  __device__ __forceinline__ void each(Write&& write, int lane, const float (&scale)[2]) const {
#pragma unroll
    for (int i = 0; i < 8 * kGroups; ++i) {
      const int second = (i >> 1) & 1;
      write(8 * (i >> 3) + (lane & 2) + (i & 1) + (i & 4), first_out(lane) + kOutStep * second,
            c[i >> 3][i & 7] * scale[second]);
    }
  }
};

}  // namespace onecat::mla_sparse
