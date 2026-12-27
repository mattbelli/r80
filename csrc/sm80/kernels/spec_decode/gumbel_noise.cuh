// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Gumbel noise per (request seed, text position, word).
//   argmax over words of score / T + noise is an exact draw from softmax(score / T). The
//   noise belongs to a place in the text, not to a step or a card: the drafter and the
//   verifying model see the same noise there and mostly draw the same word, and the word
//   that is kept is the one plain decoding would have drawn.
#pragma once

#include <cstdint>

namespace onecat::sm80 {

// Seed, position and 1 / temperature of one row. scale == 0: plain argmax.
struct DrawKey {
  uint32_t k0, k1, position;
  float scale;
};

__device__ __forceinline__ DrawKey draw_key(uint64_t seed, int32_t position, float temperature) {
  const float inv = 1.0f / temperature;
  const bool draws = temperature > 0.0f && isfinite(temperature) && isfinite(inv);
  return {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32),
          static_cast<uint32_t>(position), draws ? inv : 0.0f};
}

// Philox-4x32-10: four independent 32-bit words for the words 4 * four .. 4 * four + 3.
// Bit 31 keeps these counters apart from the single draws of sampler.cu.
__device__ __forceinline__ uint4 draw_bits(const DrawKey& key, uint32_t four) {
  uint4 c = make_uint4(key.position, 0u, 0x80000000u | four, 0u);
  uint32_t k0 = key.k0, k1 = key.k1;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(0xD2511F53u, c.x);
    const uint32_t lo0 = 0xD2511F53u * c.x;
    const uint32_t hi1 = __umulhi(0xCD9E8D57u, c.z);
    const uint32_t lo1 = 0xCD9E8D57u * c.z;
    c = make_uint4(hi1 ^ c.y ^ k0, lo1, hi0 ^ c.w ^ k1, lo0);
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return c;
}

// -log(-log(1 - v)) with v uniform in (0, 1). Large noise comes from small v, where
// floats are finest, so the upper tail is resolved down to 2^-33 (noise up to 22.9).
__device__ __forceinline__ float gumbel(uint32_t bits) {
  const float v = fminf((static_cast<float>(bits) + 0.5f) * 0x1p-32f, 0x1.fffffep-1f);
  return -logf(-log1pf(-v));
}

__device__ __forceinline__ float word_noise(const DrawKey& key, int32_t word) {
  const uint4 r = draw_bits(key, static_cast<uint32_t>(word) >> 2);
  const int32_t j = word & 3;
  return gumbel(j == 0 ? r.x : (j == 1 ? r.y : (j == 2 ? r.z : r.w)));
}

}  // namespace onecat::sm80
