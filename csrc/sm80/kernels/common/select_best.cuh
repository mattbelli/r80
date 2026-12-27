// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The best 32 or 64 FP16 scores inside one 256-thread CTA.
// Two levels cover a whole vocabulary: the N best rows always lie in the N
// 64-row tiles with the largest maxima, so a CTA picks tiles first, then rows.
// Sorting networks over warp shuffles: the order depends only on the scores.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::select {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTileRows = 64;

// Order-preserving FP16 -> 1..65535. NaN maps to 0, which never counts as a score.
__device__ __forceinline__ uint32_t order_key(half h) {
  const uint32_t b = __half_as_ushort(h);
  if ((b & 0x7FFFu) > 0x7C00u) return 0u;
  return (b & 0x8000u) ? (0xFFFFu - b) : (b | 0x8000u);
}

__device__ __forceinline__ half key_to_half(uint32_t key) {
  return __ushort_as_half(
      static_cast<uint16_t>((key & 0x8000u) ? (key & 0x7FFFu) : (0xFFFFu - key)));
}

// A ranked entry: larger is better, equal scores go to the lower index.
__device__ __forceinline__ uint32_t entry(uint32_t key, int index) {
  return (key << 16) | (0xFFFFu - static_cast<uint32_t>(index));
}
__device__ __forceinline__ uint32_t entry_key(uint32_t e) { return e >> 16; }
__device__ __forceinline__ int entry_index(uint32_t e) {
  return (e >> 16) == 0u ? -1 : static_cast<int>(0xFFFFu - (e & 0xFFFFu));
}

// 32 * R entries of one warp, best first over (r, lane).
template <int R>
struct TopList {
  uint32_t v[R];
};

template <int R>
struct TopSmem {
  uint32_t list[kWarps][32 * R];
};

// Lanes `lane` and `lane ^ mask` swap so that the lower lane holds the larger one.
__device__ __forceinline__ void exchange(uint32_t& v, int mask, int high_bit) {
  const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  v = (static_cast<int>(threadIdx.x) & high_bit) == 0 ? max(v, o) : min(v, o);
}

__device__ __forceinline__ void settle(uint32_t& v) {  // bitonic -> sorted
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) exchange(v, s, s);
}

__device__ __forceinline__ void sort_lanes(uint32_t& v) {
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    exchange(v, k - 1, k >> 1);
#pragma unroll
    for (int s = k >> 2; s > 0; s >>= 1) exchange(v, s, s);
  }
}

// a <- the best 32 * R entries of two ranked lists.
template <int R>
__device__ __forceinline__ void keep_best(TopList<R>& a, const TopList<R>& b) {
  static_assert(R == 1 || R == 2, "lists hold 32 or 64 entries");
#pragma unroll
  for (int r = 0; r < R; ++r)
    a.v[r] = max(a.v[r], __shfl_xor_sync(0xFFFFFFFFu, b.v[R - 1 - r], 31));
  if (R == 2) {
    const uint32_t hi = max(a.v[0], a.v[R - 1]);
    a.v[R - 1] = min(a.v[0], a.v[R - 1]);
    a.v[0] = hi;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) settle(a.v[r]);
}

// The best entries among the K per lane of this warp.
template <int R, int K>
__device__ __forceinline__ TopList<R> best_of_warp(const uint32_t (&in)[K]) {
  constexpr int kLists = K / R;
  TopList<R> l[kLists];
#pragma unroll
  for (int i = 0; i < kLists; ++i) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      l[i].v[r] = in[i * R + r];
      sort_lanes(l[i].v[r]);
    }
    if (R == 2) {  // two sorted halves -> one ranked list
      const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, l[i].v[R - 1], 31);
      l[i].v[R - 1] = min(l[i].v[0], o);
      l[i].v[0] = max(l[i].v[0], o);
      settle(l[i].v[0]);
      settle(l[i].v[R - 1]);
    }
  }
#pragma unroll
  for (int gap = 1; gap < kLists; gap <<= 1)
#pragma unroll
    for (int i = 0; i + gap < kLists; i += 2 * gap) keep_best(l[i], l[i + gap]);
  return l[0];
}

// Merges the lists of all warps into sm.list[0]. Returns after a barrier.
template <int R>
__device__ __forceinline__ void best_of_block(TopList<R> mine, TopSmem<R>& sm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
  for (int gap = 1; gap < kWarps; gap <<= 1) {
    const int turn = warp & (2 * gap - 1);
    if (turn == gap) {
#pragma unroll
      for (int r = 0; r < R; ++r) sm.list[warp][32 * r + lane] = mine.v[r];
    }
    __syncthreads();
    if (turn == 0) {
      TopList<R> other;
#pragma unroll
      for (int r = 0; r < R; ++r) other.v[r] = sm.list[warp + gap][32 * r + lane];
      keep_best(mine, other);
    }
  }
  if (warp == 0) {
#pragma unroll
    for (int r = 0; r < R; ++r) sm.list[0][32 * r + lane] = mine.v[r];
  }
  __syncthreads();
}

// Eight packed keys -> entries first + 0..7.
__device__ __forceinline__ void unpack_entries(uint4 v, int first, uint32_t* out) {
  const auto two = [&](uint32_t w, int j) {
    out[j] = entry(w & 0xFFFFu, first + j);
    out[j + 1] = entry(w >> 16, first + j + 1);
  };
  two(v.x, 0);
  two(v.y, 2);
  two(v.z, 4);
  two(v.w, 6);
}

// Loads values[at * 8 .. at * 8 + 7] of a row of `count`; absent ones are `fill`.
// `aligned16` says whether the row starts on a 16-byte boundary.
__device__ __forceinline__ uint4 load_eight(const uint16_t* values, int at, int count,
                                            bool aligned16, uint32_t fill) {
  const int i = at * 8;
  if (aligned16 && i + 7 < count) return *reinterpret_cast<const uint4*>(values + i);
  const auto one = [&](int j) -> uint32_t {
    return i + j < count ? values[i + j] : fill;
  };
  const auto two = [&](int j) { return one(j) | (one(j + 1) << 16); };
  return make_uint4(two(0), two(2), two(4), two(6));
}

}  // namespace onecat::select
