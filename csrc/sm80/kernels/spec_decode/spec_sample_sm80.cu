// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — SM80 sampled speculation decided on the card.
//   1. onecat_spec_sample_draft draws a draft word from the merged ranked lists of
//      all ranks and keeps its proposal distribution q.
//   2. onecat_spec_sample_verify looks at one row per draft plus a last one: it keeps
//      the draft with probability min(1, p / q), otherwise it draws from
//      norm(max(0, p - q)); the last row draws from p. It writes the word that
//      follows, which equals the draft exactly when the draft was kept.
// Filters, seeds and summation order are those of the host samplers (leviathan.rs,
// mtp_stochastic.rs): same words, apart from rounding inside exp(). Every rank
// computes the same words from the same gathered lists. Safe inside CUDA graphs.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"

#include "onecat/ops_spec_decode.h"
#include "runtime/internal.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace {

constexpr int kList = ONECAT_SPEC_SAMPLE_LIST;  // ranked words per rank and row
constexpr int kMaxRanks = 8;
constexpr int kMaxThreads = kList * kMaxRanks;
constexpr int kKeep = 64;  // merged words a target row can keep

constexpr uint64_t kDraftDomain = 0xD4AF75EED0000001ull;
constexpr uint64_t kAcceptDomain = 0xA55E77109B3C2F1Dull;
constexpr uint64_t kResampleDomain = 0x52E5A3174D8F9C2Bull;
constexpr uint64_t kStepMix = 0x9E3779B97F4A7C15ull;

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

__device__ __forceinline__ float uniform_float(uint64_t seed) {
  return static_cast<float>(static_cast<uint32_t>(splitmix64(seed) >> 40)) *
         (1.0f / 16777216.0f);
}

__device__ __forceinline__ double uniform_double(uint64_t seed) {
  return static_cast<double>(splitmix64(seed) >> 11) * (1.0 / 9007199254740992.0);
}

struct RowSmem {
  float in_score[kMaxThreads];
  int in_id[kMaxThreads];
  float score[kKeep];  // merged, best first, lower word on equal scores
  int id[kKeep];
  float weight[kKeep];
  int q_id[kList];
  float q_prob[kList];
  float q_at[kKeep];
  float tail;  // best of the last listed scores of all ranks
  int valid;
};

struct RowInfo {
  int words;     // merged words, at most the asked number
  bool greedy;   // the filter leaves only the best word
  float inv_t;
};

__device__ __forceinline__ RowInfo row_info(const OnecatSpecSampleParams& s, int words) {
  const float raw = s.temperature > 0.0f ? 1.0f / s.temperature : 1.0f;
  const bool cold = isnan(s.temperature) || s.temperature <= 0.0f || !isfinite(raw);
  return {words, cold, cold ? 1.0f : raw};
}

// Merges the ranked lists of one row and weighs the best `keep` words:
// weight = exp((score - best) / T), zero below min_p. All threads take part.
__device__ __forceinline__ RowInfo merge_row(const uint32_t* ranked, int ranks, int rows,
                                             int row, int keep,
                                             const OnecatSpecSampleParams& s, RowSmem& sm) {
  const int tid = static_cast<int>(threadIdx.x);
  const int all = ranks * kList;
  float v = -INFINITY;
  int id = INT_MAX;
  if (tid < all) {
    const int64_t block = static_cast<int64_t>(rows) * kList;
    const uint32_t* const from =
        ranked + (tid / kList) * 2 * block + static_cast<int64_t>(row) * kList + tid % kList;
    const float got = __uint_as_float(from[0]);
    const int word = static_cast<int>(from[block]);
    if (word >= 0 && isfinite(got)) {
      v = got;
      id = word;
    }
    sm.in_score[tid] = v;
    sm.in_id[tid] = id;
  }
  __syncthreads();
  int rank = INT_MAX;
  if (id != INT_MAX) {
    rank = 0;
    for (int o = 0; o < all; ++o) {
      const float ov = sm.in_score[o];
      const int oi = sm.in_id[o];
      rank += ov > v || (ov == v && (oi < id || (oi == id && o < tid)));
    }
    if (rank < keep) {
      sm.score[rank] = v;
      sm.id[rank] = id;
    }
  }
  if (tid == 0) {
    int valid = 0;
    float tail = -INFINITY;
    for (int o = 0; o < all; ++o) {
      valid += sm.in_id[o] != INT_MAX;
      if (o % kList == kList - 1) tail = fmaxf(tail, sm.in_score[o]);
    }
    sm.valid = valid;
    sm.tail = tail;
  }
  __syncthreads();
  RowInfo info = row_info(s, min(sm.valid, keep));
  if (s.top_k > 0 && s.top_k < info.words) info.words = s.top_k;
  if (info.greedy || info.words <= 1) info.words = min(info.words, 1);
  if (tid < info.words) {
    float w = expf((sm.score[tid] - sm.score[0]) * info.inv_t);
    if (s.min_p > 0.0f && tid > 0 && w < s.min_p) w = 0.0f;
    sm.weight[tid] = w;
  }
  __syncthreads();
  return info;
}

// Thread 0: applies top_p and turns the weights into probabilities. Weights only
// fall along the list, so the first zero ends it. Returns the number of words left.
__device__ __forceinline__ int normalize_row(const RowInfo& info, float top_p, RowSmem& sm) {
  int live = 0;
  float sum = 0.0f;
  while (live < info.words && sm.weight[live] > 0.0f) sum += sm.weight[live++];
  if (top_p > 0.0f && top_p < 1.0f && sum > 0.0f) {
    const float inv = 1.0f / sum;
    float cum = 0.0f;
    int kept = 0;
    while (kept < live &&
           (kept == 0 || cum < top_p || sm.score[kept] == sm.score[kept - 1])) {
      cum += sm.weight[kept] * inv;
      ++kept;
    }
    live = kept;
  }
  double total = 0.0;
  for (int i = 0; i < live; ++i) total += static_cast<double>(sm.weight[i]);
  const double inv = 1.0 / total;
  for (int i = 0; i < live; ++i)
    sm.weight[i] = static_cast<float>(static_cast<double>(sm.weight[i]) * inv);
  return live;
}

struct DraftArgs {
  const uint32_t* ranked;
  const OnecatSpecSampleParams* params;
  int32_t* out_tokens;
  int32_t* out_q_ids;
  float* out_q_probs;
  int ranks, rows, steps, step;
};

__global__ __launch_bounds__(kMaxThreads) void spec_sample_draft_kernel(const DraftArgs p) {
  __shared__ RowSmem sm;
  __shared__ int left;
  const int tid = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.x);
  const OnecatSpecSampleParams s = p.params[row];
  const RowInfo info = merge_row(p.ranked, p.ranks, p.rows, row, kList, s, sm);
  if (tid == 0) {
    int live = normalize_row(info, s.top_p, sm);
    if (live == 0) {  // nothing listed at all: word 0, as on the host
      sm.id[0] = 0;
      sm.weight[0] = 1.0f;
      live = 1;
    }
    const float u =
        uniform_float((s.round_seed ^ kDraftDomain) + static_cast<uint64_t>(p.step) * kStepMix);
    float acc = 0.0f;
    int pick = live - 1;
    for (int i = 0; i < live; ++i) {
      acc += sm.weight[i];
      if (u < acc) {
        pick = i;
        break;
      }
    }
    p.out_tokens[row] = sm.id[pick];
    left = live;
  }
  __syncthreads();
  if (tid >= kList) return;
  const int64_t at = (static_cast<int64_t>(row) * p.steps + p.step) * kList + tid;
  p.out_q_ids[at] = tid < left ? sm.id[tid] : -1;
  p.out_q_probs[at] = tid < left ? sm.weight[tid] : 0.0f;
}

struct VerifyArgs {
  const uint32_t* ranked;
  const OnecatSpecSampleParams* params;
  const int32_t* drafts;
  const int32_t* q_ids;
  const float* q_probs;
  int32_t* out_tokens;
  int32_t* out_uncovered;
  float margin;
  int ranks, rows, steps;
};

// True if no unlisted word can belong to the filtered distribution. An unlisted word
// scores at most `margin` above the last listed word of its rank.
__device__ __forceinline__ bool row_covered(const OnecatSpecSampleParams& s,
                                            const RowInfo& info, float margin,
                                            const RowSmem& sm) {
  if (sm.valid == 0) return false;
  if (info.greedy || s.top_k == 1) return true;
  const float reach = sm.tail + margin;
  if (s.top_k > 0 && s.top_k <= kList && s.top_k <= sm.valid && reach < sm.score[s.top_k - 1])
    return true;
  if (!(s.min_p > 0.0f && s.min_p < 1.0f)) return false;
  const float cut = sm.score[0] + s.temperature * logf(s.min_p) -
                    (1e-3f * fmaxf(s.temperature, 1.0f) + 1e-4f);
  return isfinite(cut) && reach < cut && (sm.valid <= kKeep || sm.score[kKeep - 1] < cut);
}

__global__ __launch_bounds__(kMaxThreads) void spec_sample_verify_kernel(const VerifyArgs p) {
  __shared__ RowSmem sm;
  const int tid = static_cast<int>(threadIdx.x);
  const int k1 = p.steps + 1;
  const int seq = static_cast<int>(blockIdx.y);
  const int j = static_cast<int>(blockIdx.x);
  const int row = seq * k1 + j;
  const OnecatSpecSampleParams s = p.params[seq];
  const RowInfo info = merge_row(p.ranked, p.ranks, p.rows * k1, row, kKeep, s, sm);

  const bool last = j == p.steps;
  if (!last && tid < kList) {
    const int64_t at = (static_cast<int64_t>(seq) * p.steps + j) * kList + tid;
    sm.q_id[tid] = p.q_ids[at];
    sm.q_prob[tid] = p.q_probs[at];
  }
  __syncthreads();
  if (!last && tid < info.words) {
    float q = 0.0f;
    for (int i = 0; i < kList; ++i)
      if (sm.q_id[i] == sm.id[tid]) q = sm.q_prob[i];
    sm.q_at[tid] = q;
  }
  __syncthreads();
  if (tid != 0) return;
  p.out_uncovered[row] = row_covered(s, info, p.margin, sm) ? 0 : 1;
  const int live = normalize_row(info, s.top_p, sm);
  if (live == 0 || info.greedy || s.top_k == 1) {
    p.out_tokens[row] = sm.valid > 0 ? sm.id[0] : 0;
    return;
  }
  const uint64_t base = s.round_seed ^ s.request_seed;
  const uint64_t seed = s.request_seed ^ (base + static_cast<uint64_t>(j) * kStepMix);
  const auto draw = [&](double u) {
    double acc = 0.0;
    for (int i = 0; i < live; ++i) {
      acc += static_cast<double>(sm.weight[i]);
      if (u < acc) return sm.id[i];
    }
    return sm.id[live - 1];
  };
  if (last) {
    p.out_tokens[row] = draw(uniform_double(seed ^ kAcceptDomain));
    return;
  }
  const int draft = p.drafts[static_cast<int64_t>(seq) * p.steps + j];
  double p_d = 0.0, q_d = 0.0;
  for (int i = 0; i < live; ++i)
    if (sm.id[i] == draft) p_d = static_cast<double>(sm.weight[i]);
  for (int i = 0; i < kList; ++i)
    if (sm.q_id[i] == draft) q_d = static_cast<double>(sm.q_prob[i]);
  if (q_d > 0.0 && (p_d >= q_d || uniform_double(seed ^ kAcceptDomain) * q_d < p_d)) {
    p.out_tokens[row] = draft;
    return;
  }
  const double u = uniform_double(seed ^ kResampleDomain);
  double rest = 0.0;
  for (int i = 0; i < live; ++i) {
    const double d = static_cast<double>(sm.weight[i]) - static_cast<double>(sm.q_at[i]);
    if (d > 0.0) rest += d;
  }
  if (rest <= 0.0) {
    p.out_tokens[row] = draw(u);
    return;
  }
  const double stop = u * rest;
  double acc = 0.0;
  int word = sm.id[0];
  for (int i = 0; i < live; ++i) {
    const double d = static_cast<double>(sm.weight[i]) - static_cast<double>(sm.q_at[i]);
    if (d > 0.0) {
      word = sm.id[i];
      acc += d;
      if (stop < acc) break;
    }
  }
  p.out_tokens[row] = word;
}

OnecatStatus invalid(const char* what) {
  onecat::detail::set_last_error("onecat_spec_sample: %s", what);
  return ONECAT_ERR_INVALID_ARG;
}

unsigned int threads_for(int ranks) {
  return static_cast<unsigned int>(std::max(kKeep, ranks * kList));
}

}  // namespace

extern "C" OnecatStatus onecat_spec_sample_draft(const OnecatSpecSampleDraftDesc* desc,
                                                 OnecatStream stream) {
  if (desc == nullptr) return invalid("null descriptor");
  const OnecatSpecSampleDraftDesc& d = *desc;
  if (d.ranked == nullptr || d.params == nullptr || d.out_tokens == nullptr ||
      d.out_q_ids == nullptr || d.out_q_probs == nullptr)
    return invalid("null pointer");
  if (d.tp_size < 1 || d.tp_size > kMaxRanks || d.rows < 1 || d.step < 0 || d.step >= d.steps)
    return invalid("bad shape");
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  const DraftArgs p{static_cast<const uint32_t*>(d.ranked), d.params, d.out_tokens,
                    d.out_q_ids, d.out_q_probs, d.tp_size, d.rows, d.steps, d.step};
  spec_sample_draft_kernel<<<static_cast<unsigned int>(d.rows), threads_for(d.tp_size), 0,
                             onecat::detail::unwrap_stream(stream)>>>(p);
  return onecat::sm70::check_kernel_launch("spec_sample_draft_kernel");
}

extern "C" OnecatStatus onecat_spec_sample_verify(const OnecatSpecSampleVerifyDesc* desc,
                                                  OnecatStream stream) {
  if (desc == nullptr) return invalid("null descriptor");
  const OnecatSpecSampleVerifyDesc& d = *desc;
  if (d.ranked == nullptr || d.params == nullptr || d.drafts == nullptr ||
      d.q_ids == nullptr || d.q_probs == nullptr || d.out_tokens == nullptr ||
      d.out_uncovered == nullptr)
    return invalid("null pointer");
  if (d.tp_size < 1 || d.tp_size > kMaxRanks || d.rows < 1 || d.steps < 1 ||
      !(d.list_margin >= 0.0f))
    return invalid("bad shape");
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  const VerifyArgs p{static_cast<const uint32_t*>(d.ranked), d.params, d.drafts, d.q_ids,
                     d.q_probs, d.out_tokens, d.out_uncovered, d.list_margin, d.tp_size,
                     d.rows, d.steps};
  const dim3 grid(static_cast<unsigned int>(d.steps + 1), static_cast<unsigned int>(d.rows));
  spec_sample_verify_kernel<<<grid, threads_for(d.tp_size), 0,
                              onecat::detail::unwrap_stream(stream)>>>(p);
  return onecat::sm70::check_kernel_launch("spec_sample_verify_kernel");
}
