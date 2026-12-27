// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Draws from the nucleus (top-p) of a vocabulary-sharded output head, without
// gathering scores and without waiting for the CPU.
//   Ordered by score / T + Gumbel noise (gumbel_noise.cuh), words are draws without replacement.
//   The first one inside the nucleus is a draw from the nucleus. So every shard sends its few
//   first words, all shards add up the probability above each of them, and the first word with
//   less than top_p above it wins. Words of equal score are in the nucleus together, as in
//   sampler.cu. If none of the words is inside, the likeliest one is taken: with 16 words
//   that happens less than once in 10^20 rows at top_p 0.95, once in 65,536 at 0.5.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"

#include "gumbel_noise.cuh"
#include "onecat/ops_spec_decode.h"
#include "runtime/internal.hpp"

#include <climits>
#include <cstdint>

namespace {

constexpr int32_t kThreads = 512;
constexpr int32_t kWarps = kThreads / 32;
constexpr int32_t kWords = ONECAT_NUCLEUS_WORDS;  // the noisy ones, then the likeliest one
constexpr int32_t kNoisy = kWords - 1;
constexpr int32_t kPack = 3 * kWords;  // (noisy score, score, word) each
constexpr int32_t kMass = kWords + 1;  // above each word, then of all words
constexpr int32_t kKept = 4;           // per thread
constexpr int32_t kNone = INT_MAX;

struct Entry {
  float v;
  int32_t id;
};

__device__ __forceinline__ bool better(const Entry& a, const Entry& b) {
  return a.v > b.v || (a.v == b.v && a.id < b.id);
}

// The best entry of the block, on every thread.
__device__ __forceinline__ Entry block_best(Entry e, float* s_val, int32_t* s_id) {
#pragma unroll
  for (int32_t d = 16; d > 0; d >>= 1) {
    const Entry o = {__shfl_xor_sync(0xFFFFFFFFu, e.v, d), __shfl_xor_sync(0xFFFFFFFFu, e.id, d)};
    if (better(o, e)) e = o;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if ((tid & 31) == 0) {
    s_val[tid >> 5] = e.v;
    s_id[tid >> 5] = e.id;
  }
  __syncthreads();
  if (tid < 32) {
    if (tid < kWarps) e = {s_val[tid], s_id[tid]};
    else e = {-INFINITY, kNone};
#pragma unroll
    for (int32_t d = 16; d > 0; d >>= 1) {
      const Entry o = {__shfl_xor_sync(0xFFFFFFFFu, e.v, d), __shfl_xor_sync(0xFFFFFFFFu, e.id, d)};
      if (better(o, e)) e = o;
    }
    if (tid == 0) {
      s_val[kWarps] = e.v;
      s_id[kWarps] = e.id;
    }
  }
  __syncthreads();
  return {s_val[kWarps], s_id[kWarps]};
}

// A thread sees about 100 words in groups of four neighbours, which are often likely together,
// and keeps its four best. A fifth one can only matter if those four are all outside the
// nucleus.
__global__ __launch_bounds__(kThreads, 2) void local_gumbel_topk_fp16_kernel(
    const __half* __restrict__ logits, const float* __restrict__ temperatures,
    const uint64_t* __restrict__ seeds, const int32_t* __restrict__ positions,
    int32_t rows_per_seq, int32_t* __restrict__ out_packed, int32_t local_vocab_size,
    int32_t vocab_offset) {
  __shared__ float s_val[kWarps + 1];
  __shared__ int32_t s_id[kWarps + 1];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const __half* const scores = logits + static_cast<int64_t>(row) * local_vocab_size;
  const int32_t seq = row / rows_per_seq;
  const onecat::sm80::DrawKey key =
      onecat::sm80::draw_key(seeds[seq], positions[row], temperatures[seq]);
  const bool draws = key.scale > 0.0f;

  Entry kept[kKept], top = {-INFINITY, kNone};
#pragma unroll
  for (int32_t i = 0; i < kKept; ++i) kept[i] = top;
  const int32_t end = vocab_offset + local_vocab_size;
  for (int32_t four = (vocab_offset >> 2) + tid; (four << 2) < end; four += kThreads) {
    const uint4 r = draws ? onecat::sm80::draw_bits(key, static_cast<uint32_t>(four)) : uint4{};
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t id = (four << 2) + j;
      if (id >= vocab_offset && id < end) {
        const uint32_t bits = j == 0 ? r.x : (j == 1 ? r.y : (j == 2 ? r.z : r.w));
        const float score = __half2float(scores[id - vocab_offset]);
        if (score > -INFINITY) {  // neither masked nor NaN
          if (better({score, id}, top)) top = {score, id};
          Entry e = {draws ? score * key.scale + onecat::sm80::gumbel(bits) : score, id};
          if (better(e, kept[kKept - 1])) {
#pragma unroll
            for (int32_t i = 0; i < kKept; ++i) {
              const bool first = better(e, kept[i]);
              const Entry later = first ? kept[i] : e;
              if (first) kept[i] = e;
              e = later;
            }
          }
        }
      }
    }
  }

  int32_t* const out = out_packed + static_cast<int64_t>(row) * kPack;
  for (int32_t k = 0; k < kWords; ++k) {
    const Entry e = block_best(k < kNoisy ? kept[0] : top, s_val, s_id);
    if (kept[0].id == e.id) {  // this thread's best is taken
#pragma unroll
      for (int32_t i = 1; i < kKept; ++i) kept[i - 1] = kept[i];
      kept[kKept - 1] = {-INFINITY, kNone};
    }
    if (tid == 0) {
      const bool found = e.id != kNone;
      out[3 * k] = __float_as_int(e.v);
      out[3 * k + 1] =
          __float_as_int(found ? __half2float(scores[e.id - vocab_offset]) : -INFINITY);
      out[3 * k + 2] = found ? e.id : -1;
    }
  }
}

__global__ __launch_bounds__(kThreads, 2) void nucleus_mass_fp16_kernel(
    const __half* __restrict__ logits, const int32_t* __restrict__ gathered,
    const float* __restrict__ temperatures, int32_t rows_per_seq, int32_t* __restrict__ out_words,
    float* __restrict__ out_mass, int32_t world_size, int32_t num_rows, int32_t local_vocab_size) {
  __shared__ float s_score[kWords];     // of the words, in the order in which they are drawn
  __shared__ float s_sorted[kWords];    // the same, highest first
  __shared__ int32_t s_place[kWords];   // where a word is in s_sorted
  __shared__ float s_warp[kWarps][kMass];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const auto at = [&](int32_t shard, int32_t k) {
    return gathered + (static_cast<int64_t>(shard) * num_rows + row) * kPack + 3 * k;
  };

  // The first words of all shards together: every entry counts those before it.
  if (tid < kWords) {
    s_score[tid] = -INFINITY;
    out_words[static_cast<int64_t>(row) * kWords + tid] = -1;
  }
  __syncthreads();
  if (tid < world_size * kWords) {
    const int32_t shard = tid / kWords, k = tid % kWords;
    const int32_t* const mine = at(shard, k);
    const Entry e = {__int_as_float(mine[0]), mine[2]};
    int32_t before = 0;
    for (int32_t s = 0; s < world_size; ++s) {
      for (int32_t i = k < kNoisy ? 0 : kNoisy; i < (k < kNoisy ? kNoisy : kWords); ++i) {
        const int32_t* const other = at(s, i);
        before += other[2] >= 0 && better({__int_as_float(other[0]), other[2]}, e);
      }
    }
    const int32_t place = k < kNoisy ? before : kNoisy + before;
    if (e.id >= 0 && place < (k < kNoisy ? kNoisy : kWords)) {
      s_score[place] = __int_as_float(mine[1]);
      out_words[static_cast<int64_t>(row) * kWords + place] = e.id;
    }
  }
  __syncthreads();
  if (tid < kWords) {
    int32_t before = 0;
    for (int32_t i = 0; i < kWords; ++i) {
      before += s_score[i] > s_score[tid] || (s_score[i] == s_score[tid] && i < tid);
    }
    s_place[tid] = before;
    s_sorted[before] = s_score[tid];
  }
  __syncthreads();

  // Probability by the number of words with at least this score. The likeliest word sets the
  // scale, so no weight exceeds 1.
  float sorted[kWords], mass[kMass];
#pragma unroll
  for (int32_t i = 0; i < kWords; ++i) sorted[i] = s_sorted[i];
#pragma unroll
  for (int32_t i = 0; i < kMass; ++i) mass[i] = 0.0f;
  const float scale = onecat::sm80::draw_key(0, 0, temperatures[row / rows_per_seq]).scale;
  const __half* const scores = logits + static_cast<int64_t>(row) * local_vocab_size;
  for (int32_t v = tid; v < local_vocab_size; v += kThreads) {
    const float score = __half2float(scores[v]);
    if (!(score > -INFINITY)) continue;
    const float w = expf((score - sorted[0]) * scale);
    if (score <= sorted[kWords - 1]) {
      mass[kWords] += w;
    } else {
#pragma unroll
      for (int32_t i = 0; i < kWords; ++i) mass[i] += score > sorted[i] ? w : 0.0f;
      mass[kWords] += w;
    }
  }
#pragma unroll
  for (int32_t i = 0; i < kMass; ++i) {
#pragma unroll
    for (int32_t d = 16; d > 0; d >>= 1) mass[i] += __shfl_xor_sync(0xFFFFFFFFu, mass[i], d);
    if ((tid & 31) == 0) s_warp[tid >> 5][i] = mass[i];
  }
  __syncthreads();
  if (tid < kMass) {
    const int32_t from = tid < kWords ? s_place[tid] : kWords;
    float sum = 0.0f;
    for (int32_t w = 0; w < kWarps; ++w) sum += s_warp[w][from];
    out_mass[static_cast<int64_t>(row) * kMass + tid] = sum;
  }
}

__global__ __launch_bounds__(256, 2) void nucleus_pick_kernel(
    const int32_t* __restrict__ words, const float* __restrict__ mass,
    const float* __restrict__ top_ps, int32_t rows_per_seq, int32_t* __restrict__ out_token_ids,
    int32_t world_size, int32_t num_rows) {
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (row >= num_rows) return;
  const int32_t* const w = words + static_cast<int64_t>(row) * kWords;
  // Added in the order of the shards, so every shard gets the same bits.
  const auto total = [&](int32_t k) {
    float sum = 0.0f;
    for (int32_t s = 0; s < world_size; ++s) {
      sum += mass[(static_cast<int64_t>(s) * num_rows + row) * kMass + k];
    }
    return sum;
  };
  const float p = top_ps[row / rows_per_seq];
  const bool all = !(p > 0.0f && p < 1.0f);
  const float limit = p * total(kWords);
  int32_t word = w[kNoisy];
  for (int32_t k = kNoisy - 1; k >= 0; --k) {
    const float above = total(k);
    if (w[k] >= 0 && (all || above < limit || above == 0.0f)) word = w[k];
  }
  out_token_ids[row] = word >= 0 ? word : 0;
}

OnecatStatus reject(const char* what) {
  onecat::detail::set_last_error(what);
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace

extern "C" OnecatStatus onecat_local_gumbel_topk_fp16(
    const void* logits, const float* temperatures, const uint64_t* seeds,
    const int32_t* positions, int32_t rows_per_seq, int32_t* out_packed, int32_t batch_size,
    int32_t local_vocab_size, int32_t vocab_offset, OnecatStream stream) {
  if (batch_size == 0) return ONECAT_OK;
  if (batch_size < 0 || rows_per_seq <= 0 || local_vocab_size <= 0 || vocab_offset < 0 ||
      vocab_offset > INT_MAX - 4 * kThreads - 4 - local_vocab_size || logits == nullptr ||
      temperatures == nullptr || seeds == nullptr || positions == nullptr ||
      out_packed == nullptr) {
    return reject("onecat_local_gumbel_topk_fp16: invalid argument");
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_local_gumbel_topk_fp16");
  }
  local_gumbel_topk_fp16_kernel<<<static_cast<unsigned int>(batch_size), kThreads, 0,
                                  onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(logits), temperatures, seeds, positions, rows_per_seq, out_packed,
      local_vocab_size, vocab_offset);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_local_gumbel_topk_fp16");
}

extern "C" OnecatStatus onecat_nucleus_mass_fp16(
    const void* logits, const int32_t* gathered, const float* temperatures, int32_t rows_per_seq,
    int32_t* out_words, float* out_mass, int32_t world_size, int32_t batch_size,
    int32_t local_vocab_size, OnecatStream stream) {
  if (batch_size == 0) return ONECAT_OK;
  if (batch_size < 0 || rows_per_seq <= 0 || local_vocab_size <= 0 || world_size <= 0 ||
      world_size * kWords > kThreads || logits == nullptr || gathered == nullptr ||
      temperatures == nullptr || out_words == nullptr || out_mass == nullptr) {
    return reject("onecat_nucleus_mass_fp16: invalid argument");
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_nucleus_mass_fp16");
  }
  nucleus_mass_fp16_kernel<<<static_cast<unsigned int>(batch_size), kThreads, 0,
                             onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(logits), gathered, temperatures, rows_per_seq, out_words, out_mass,
      world_size, batch_size, local_vocab_size);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_nucleus_mass_fp16");
}

extern "C" OnecatStatus onecat_nucleus_pick(const int32_t* words, const float* mass,
                                            const float* top_ps, int32_t rows_per_seq,
                                            int32_t* out_token_ids, int32_t world_size,
                                            int32_t batch_size, OnecatStream stream) {
  if (batch_size == 0) return ONECAT_OK;
  if (batch_size < 0 || rows_per_seq <= 0 || world_size <= 0 || words == nullptr ||
      mass == nullptr || top_ps == nullptr || out_token_ids == nullptr) {
    return reject("onecat_nucleus_pick: invalid argument");
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_nucleus_pick");
  }
  nucleus_pick_kernel<<<static_cast<unsigned int>((batch_size + 255) / 256), 256, 0,
                        onecat::detail::unwrap_stream(stream)>>>(
      words, mass, top_ps, rows_per_seq, out_token_ids, world_size, batch_size);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_nucleus_pick");
}
