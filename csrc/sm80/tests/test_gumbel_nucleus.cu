// SPDX-License-Identifier: Apache-2.0
// Draws from the nucleus of a sharded head: the word must be the best noisy one among those with
// less than top_p above them, found here with a full sort; the same for 1 and 3 shards. Then
// word frequencies against the exact probabilities (chi-square), and the time per step.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "../kernels/spec_decode/gumbel_noise.cuh"
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"

namespace {

constexpr int kVocab = 154944;  // 3 shards of 51648
constexpr int kPerSeq = 8, kSeqs = 6, kRows = kPerSeq * kSeqs;
constexpr int kWords = ONECAT_NUCLEUS_WORDS, kPack = 3 * kWords, kMass = kWords + 1;

void ok(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL %s (%s)\n", what, onecat_last_error());
    std::exit(1);
  }
}

template <class T>
T* gpu(size_t n) {
  T* p = nullptr;
  ok(cudaMalloc(&p, n * sizeof(T)) == cudaSuccess, "cudaMalloc");
  return p;
}

template <class T>
void upload(T* dst, const std::vector<T>& src) {
  ok(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaStreamSynchronize(nullptr) == cudaSuccess, "upload");
}

__global__ void noise_kernel(const float* temps, const uint64_t* seeds, const int32_t* places,
                             float* out) {
  const int row = static_cast<int>(blockIdx.y);
  const int word = static_cast<int>(blockIdx.x * 256 + threadIdx.x);
  if (word >= kVocab) return;
  const auto key = onecat::sm80::draw_key(seeds[row / kPerSeq], places[row], temps[row / kPerSeq]);
  out[static_cast<size_t>(row) * kVocab + word] =
      key.scale > 0.0f ? onecat::sm80::word_noise(key, word) : 0.0f;
}

struct Rig {
  OnecatSession sess{};
  OnecatStream stream{};
  half* logits = gpu<half>(static_cast<size_t>(kRows) * kVocab);
  float *temps = gpu<float>(kSeqs), *top_ps = gpu<float>(kSeqs);
  float *mass = gpu<float>(3 * kRows * kMass), *noise = gpu<float>(static_cast<size_t>(kRows) * kVocab);
  uint64_t* seeds = gpu<uint64_t>(kSeqs);
  int32_t *places = gpu<int32_t>(kRows), *packed = gpu<int32_t>(3 * kRows * kPack);
  int32_t *words = gpu<int32_t>(3 * kRows * kWords), *out = gpu<int32_t>(kRows);

  void load(const std::vector<half>& scores, int shards) {
    const int lv = kVocab / shards;
    std::vector<half> h(scores.size());
    for (int s = 0; s < shards; ++s)
      for (int r = 0; r < kRows; ++r)
        std::copy_n(&scores[static_cast<size_t>(r) * kVocab + s * lv], lv,
                    &h[(static_cast<size_t>(s) * kRows + r) * lv]);
    upload(logits, h);
  }

  std::vector<int32_t> draw(int shards) {
    const int lv = kVocab / shards;
    const auto shard = [&](int s) { return logits + static_cast<size_t>(s) * kRows * lv; };
    for (int s = 0; s < shards; ++s)
      ok(onecat_local_gumbel_topk_fp16(shard(s), temps, seeds, places, kPerSeq,
                                       packed + s * kRows * kPack, kRows, lv, s * lv,
                                       stream) == ONECAT_OK, "first words");
    for (int s = 0; s < shards; ++s)
      ok(onecat_nucleus_mass_fp16(shard(s), packed, temps, kPerSeq, words + s * kRows * kWords,
                                  mass + s * kRows * kMass, shards, kRows, lv,
                                  stream) == ONECAT_OK, "mass");
    ok(onecat_nucleus_pick(words + (shards - 1) * kRows * kWords, mass, top_ps, kPerSeq, out,
                           shards, kRows, stream) == ONECAT_OK, "pick");
    ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
    std::vector<int32_t> got(kRows), all(3 * kRows * kWords);
    cudaMemcpy(got.data(), out, kRows * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(all.data(), words, all.size() * 4, cudaMemcpyDeviceToHost);
    for (int i = kRows * kWords; i < shards * kRows * kWords; ++i)
      ok(all[i] == all[i % (kRows * kWords)], "the shards disagree about the first words");
    return got;
  }
};

uint64_t state = 88172645463325252ull;
uint64_t rnd() {
  state ^= state << 13, state ^= state >> 7, state ^= state << 17;
  return state;
}
double normal() {
  const double u = ((rnd() >> 11) + 0.5) * 0x1p-53, v = (rnd() >> 11) * 0x1p-53;
  return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
}

// Kinds of rows: likely neighbours over noise, a long tail, many ties, a flat row, few words.
float score_of(int kind, int base, int v) {
  const double g = normal();
  if (kind == 0) return static_cast<float>(v >= base && v < base + 10 ? 11.0 + g : g);
  if (kind == 1) return static_cast<float>(14.0 - 1.3 * std::log(1.0 + (v * 50021ll + base) % kVocab));
  if (kind == 2) return static_cast<float>(0.5 * std::round(5.0 * g));
  if (kind == 3) return v >= kVocab - 300 ? -INFINITY : static_cast<float>(2.0 * g);
  return v == base || v == base + 3 || v == 77 ? 3.0f + 0.25f * static_cast<float>(v & 3) : -INFINITY;
}

// The best noisy word among those with less than `limit` of the mass above them.
int expected(const half* score, const float* noise, const std::vector<int>& order, double t,
             double p) {
  const auto at = [&](int i) { return static_cast<double>(__half2float(score[order[i]])); };
  const auto weight = [&](int i) { return t > 0.0 ? std::exp((at(i) - at(0)) / t) : 1.0; };
  double all = 0.0, above = 0.0;
  for (int i = 0; i < kVocab && at(i) > -INFINITY; ++i) all += weight(i);
  int best = -1;
  float high = -INFINITY;
  const float scale = t > 0.0 ? 1.0f / static_cast<float>(t) : 1.0f;
  for (int i = 0; i < kVocab && at(i) > -INFINITY;) {
    if (above > 0.0 && t > 0.0 && p < 1.0 && !(above < p * all)) break;
    double tie = 0.0;
    int j = i;
    for (; j < kVocab && at(j) == at(i); ++j) {
      tie += weight(j);
      const float n = __half2float(score[order[j]]) * scale + noise[order[j]];
      if (n > high || (n == high && order[j] < best)) high = n, best = order[j];
    }
    above += tie, i = j;
    if (t <= 0.0) break;
  }
  return best;
}

double chi_z(double chi, int df) {
  const double a = 2.0 / (9.0 * df);
  return (std::cbrt(chi / df) - (1.0 - a)) / std::sqrt(a);
}

}  // namespace

int main() {
  Rig g;
  ok(onecat_session_create(0, &g.sess) == ONECAT_OK, "session");
  ok(onecat_stream_create(g.sess, 0, &g.stream) == ONECAT_OK, "stream");
  const std::vector<float> temps = {1.0f, 0.7f, 0.0f, 1.0f, 1.6f, 1.0f};
  const std::vector<float> ps = {0.95f, 0.9f, 0.95f, 0.7f, 0.99f, 1.0f};
  std::vector<half> scores(static_cast<size_t>(kRows) * kVocab);
  std::vector<float> noise(scores.size());
  std::vector<int> order(kVocab);
  int later = 0, edge = 0;
  for (int trial = 0; trial < 10; ++trial) {
    std::vector<uint64_t> seeds(kSeqs);
    std::vector<int32_t> places(kRows);
    for (auto& s : seeds) s = rnd();
    for (auto& p : places) p = static_cast<int32_t>(rnd() % 500000);
    for (int r = 0; r < kRows; ++r) {
      const int base = static_cast<int>(rnd() % (kVocab - 64));
      for (int v = 0; v < kVocab; ++v)
        scores[static_cast<size_t>(r) * kVocab + v] = __float2half(score_of((trial + r) % 5, base, v));
    }
    upload(g.temps, temps), upload(g.top_ps, ps), upload(g.seeds, seeds), upload(g.places, places);
    noise_kernel<<<dim3((kVocab + 255) / 256, kRows), 256>>>(g.temps, g.seeds, g.places, g.noise);
    ok(cudaMemcpy(noise.data(), g.noise, noise.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "noise");
    g.load(scores, 1);
    const auto one = g.draw(1);
    g.load(scores, 3);
    ok(g.draw(3) == one, "1 and 3 shards draw different words");
    for (int r = 0; r < kRows; ++r) {
      const half* s = &scores[static_cast<size_t>(r) * kVocab];
      const float* n = &noise[static_cast<size_t>(r) * kVocab];
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return __half2float(s[a]) > __half2float(s[b]); });
      const double t = temps[r / kPerSeq], p = ps[r / kPerSeq];
      const int low = expected(s, n, order, t, p * (1.0 - 2e-5)), high = expected(s, n, order, t, p * (1.0 + 2e-5));
      if (one[r] != low && one[r] != high) std::printf("row %d: %d, not %d\n", r, one[r], high);
      ok(one[r] == low || one[r] == high, "not the best noisy word of the nucleus");
      edge += low != high, later += expected(s, n, order, t, 1.0) != one[r];
    }
  }
  std::printf("%d rows right, %d of them drew another word without top_p, %d at the edge\n",
              10 * kRows, later, edge);
  ok(later > 0, "top_p never mattered");

  // One row again and again: 600 words, top_p cuts in the middle.
  std::vector<double> want(kVocab, 0.0), got(kVocab, 0.0);
  std::vector<half> row(kVocab, __float2half(-INFINITY));
  double all = 0.0, inside = 0.0;
  for (int i = 0; i < 600; ++i) row[(i * 50021ll) % kVocab] = __float2half(10.0f - 1.3f * std::log(1.0f + i));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return __half2float(row[a]) > __half2float(row[b]); });
  for (int i = 0; i < 600; ++i) all += std::exp(__half2float(row[order[i]]) - 10.0);
  for (int i = 0; i < 600;) {
    if (!(inside < 0.8 * all)) break;
    const float s = __half2float(row[order[i]]);
    double tie = 0.0;
    for (; i < 600 && __half2float(row[order[i]]) == s; ++i) tie += want[order[i]] = std::exp(s - 10.0);
    inside += tie;
  }
  for (int r = 0; r < kRows; ++r) std::copy(row.begin(), row.end(), &scores[static_cast<size_t>(r) * kVocab]);
  g.load(scores, 3);
  upload(g.temps, std::vector<float>(kSeqs, 1.0f)), upload(g.top_ps, std::vector<float>(kSeqs, 0.8f));
  const int steps = 4000;
  for (int s = 0; s < steps; ++s) {
    std::vector<uint64_t> seeds(kSeqs);
    std::vector<int32_t> places(kRows);
    for (int q = 0; q < kSeqs; ++q) seeds[q] = 1234567u + q;
    for (int r = 0; r < kRows; ++r) places[r] = s * kPerSeq + r % kPerSeq;
    upload(g.seeds, seeds), upload(g.places, places);
    for (const int w : g.draw(3)) got[w] += 1.0;
  }
  double chi = 0.0, rest_w = 0.0, rest_g = 0.0;
  int df = -1;
  for (int v = 0; v < kVocab; ++v) {
    const double e = want[v] / inside * steps * kRows;
    ok(e > 0.0 || got[v] == 0.0, "a word outside the nucleus was drawn");
    if (e == 0.0) continue;
    if (e < 10.0) { rest_w += e, rest_g += got[v]; continue; }
    chi += (got[v] - e) * (got[v] - e) / e, ++df;
  }
  if (rest_w >= 5.0) chi += (rest_g - rest_w) * (rest_g - rest_w) / rest_w, ++df;
  std::printf("%d draws at top_p 0.8: chi2=%.1f df=%d z=%.2f\n", steps * kRows, chi, df, chi_z(chi, df));
  ok(chi_z(chi, df) < 4.0, "word frequencies differ from the nucleus");

  const int lv = kVocab / 3;
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b), cudaEventRecord(a);
  for (int i = 0; i < 200; ++i) {
    onecat_local_gumbel_topk_fp16(g.logits, g.temps, g.seeds, g.places, kPerSeq, g.packed, kPerSeq, lv, 0, g.stream);
    onecat_nucleus_mass_fp16(g.logits, g.packed, g.temps, kPerSeq, g.words, g.mass, 3, kPerSeq, lv, g.stream);
    onecat_nucleus_pick(g.words, g.mass, g.top_ps, kPerSeq, g.out, 3, kPerSeq, g.stream);
  }
  ok(onecat_stream_sync(g.stream) == ONECAT_OK, "sync");
  cudaEventRecord(b), cudaEventSynchronize(b);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, a, b);
  std::printf("%d rows of %d words: %.1f us\nPASS\n", kPerSeq, lv, ms * 1000.0f / 200.0f);
  return 0;
}
