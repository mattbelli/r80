// SPDX-License-Identifier: Apache-2.0
// Full-vocabulary Gumbel-max sampling on a sharded head: same word for every split of the
// vocabulary, plain argmax at temperature 0, word frequencies and neighbouring positions
// checked against exact softmax probabilities (chi-square). The drafter must draw the
// words that the verify rows draw from the same scores.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "onecat/ops_norm_quant.h"
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"

namespace {

constexpr int kVocab = 129408;  // 3 shards of 43136
constexpr int kRows = 192;
constexpr int kPerSeq = 6;

void ok(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL %s (%s)\n", what, onecat_last_error());
    std::exit(1);
  }
}

// cudaMemcpy may return before a small upload has arrived, and the kernels run on another
// stream: wait for the default stream.
void upload(void* dst, const void* src, size_t bytes) {
  // The copy may return before the data is there, and streams of the library do not wait for it.
  ok(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess,
     "upload");
  ok(cudaStreamSynchronize(nullptr) == cudaSuccess, "upload");
}

template <class T>
T* gpu(size_t n) {
  T* p = nullptr;
  ok(cudaMalloc(&p, n * sizeof(T)) == cudaSuccess, "cudaMalloc");
  return p;
}

struct Rig {
  OnecatSession sess{};
  OnecatStream stream{};
  half* logits = gpu<half>(static_cast<size_t>(kRows) * kVocab);
  float* temps = gpu<float>(kRows);
  uint64_t* seeds = gpu<uint64_t>(kRows);
  int32_t* places = gpu<int32_t>(kRows);
  float* vals = gpu<float>(kRows);
  int32_t* ids = gpu<int32_t>(kRows);

  // Every row holds the same scores, stored as `shards` blocks of [rows, vocab / shards].
  void load(const std::vector<float>& scores, float t, int shards) {
    const int lv = kVocab / shards;
    std::vector<half> h(static_cast<size_t>(kRows) * kVocab);
    for (int s = 0; s < shards; ++s)
      for (int r = 0; r < kRows; ++r)
        for (int v = 0; v < lv; ++v)
          h[(static_cast<size_t>(s) * kRows + r) * lv + v] = __float2half(scores[s * lv + v]);
    upload(logits, h.data(), h.size() * sizeof(half));
    std::vector<float> ts(kRows, t);
    upload(temps, ts.data(), kRows * 4);
  }

  std::vector<int32_t> draw(uint64_t step, int shards) {
    std::vector<uint64_t> sd(kRows);
    std::vector<int32_t> at(kRows);
    for (int r = 0; r < kRows; ++r) {
      sd[r] = 1234567u + r;  // one per sequence of kPerSeq rows
      at[r] = static_cast<int32_t>(step) * kPerSeq + r % kPerSeq;
    }
    upload(seeds, sd.data(), kRows * 8);
    upload(places, at.data(), kRows * 4);
    const int lv = kVocab / shards;
    std::vector<float> best(kRows, -INFINITY), v(kRows);
    std::vector<int32_t> word(kRows, -1), id(kRows);
    for (int s = 0; s < shards; ++s) {
      ok(onecat_local_gumbel_argmax_fp16(logits + static_cast<size_t>(s) * kRows * lv, temps,
                                         seeds, places, kPerSeq, vals, ids, kRows, lv,
                                         s * lv, stream) == ONECAT_OK, "kernel");
      ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
      cudaMemcpy(v.data(), vals, kRows * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(id.data(), ids, kRows * 4, cudaMemcpyDeviceToHost);
      for (int r = 0; r < kRows; ++r)
        if (v[r] > best[r] || word[r] < 0) best[r] = v[r], word[r] = id[r];
    }
    return word;
  }
};

// Standard score of a chi-square statistic (Wilson-Hilferty).
double chi_z(double chi, int df) {
  const double a = 2.0 / (9.0 * df);
  return (std::cbrt(chi / df) - (1.0 - a)) / std::sqrt(a);
}

// Drafts of `users` sequences against verify rows that see the same scores. All values are
// multiples of 1/8, so base score + word-to-word table is exact in FP16 on both sides.
void drafts_match_verify_rows(Rig& g, int users, float t) {
  constexpr int kV = 43136, kSteps = 5;
  static half* emb = gpu<half>(static_cast<size_t>(kV) * 256);
  static uint16_t* head = gpu<uint16_t>(static_cast<size_t>(kV) * 256);
  static int32_t *prev = gpu<int32_t>(16), *out = gpu<int32_t>(80), *anchor = gpu<int32_t>(16);
  static char* ws = gpu<char>(16384);
  std::vector<half> e(static_cast<size_t>(kV) * 256, __float2half(0.0f)), base(users * kSteps * kV);
  std::vector<uint16_t> h(static_cast<size_t>(kV) * 256, 0);
  uint32_t x = 2463534242u + users;
  const auto rnd = [&] { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; };
  std::vector<float> ev(kV), hv(kV), bv(base.size());
  for (int v = 0; v < kV; ++v) {
    e[v * 256ll + 7] = __float2half(ev[v] = static_cast<float>(rnd() % 5) - 2.0f);
    hv[v] = 0.125f * static_cast<float>(rnd() % 17);
    h[v * 256ll + 7] = __bfloat16_as_ushort(__float2bfloat16(hv[v]));
  }
  for (size_t i = 0; i < bv.size(); ++i) {
    const uint32_t u = rnd() % 4096;  // a few likely words per row
    bv[i] = u < 3 ? 12.0f + static_cast<float>(u) : 0.125f * static_cast<float>(u % 32);
    base[i] = __float2half(bv[i]);
  }
  upload(emb, e.data(), e.size() * 2);
  upload(head, h.data(), h.size() * 2);
  std::vector<float> ts(kRows, t);
  upload(g.temps, ts.data(), kRows * 4);
  int same = 0, greedy = 0;
  for (int trial = 0; trial < 40; ++trial) {
    std::vector<uint64_t> sd(kRows);
    std::vector<int32_t> at(16), first(16), d(80), w(users * kSteps), place(users * kSteps);
    for (int u = 0; u < 16; ++u) sd[u] = rnd() * 4294967311ull, at[u] = rnd() % 400000, first[u] = rnd() % kV;
    upload(g.seeds, sd.data(), kRows * 8);
    upload(anchor, at.data(), 64);
    upload(prev, first.data(), 64);
    upload(g.logits, base.data(), base.size() * 2);
    OnecatSpecMarkovDesc m{};
    m.base_logits_fp16 = g.logits, m.markov_embed_fp16 = emb, m.markov_head_bf16 = head;
    m.prev_or_anchor_tokens = prev, m.draft_out = out, m.workspace = ws, m.workspace_bytes = 16384;
    m.draw_temperatures = g.temps, m.draw_seeds = g.seeds, m.draw_positions = anchor;
    m.num_seqs = users, m.block_size = kSteps, m.local_vocab = kV, m.full_vocab = kV;
    ok(onecat_spec_markov_multi_step_bf16(&m, g.stream) == ONECAT_OK, "draft kernel");
    ok(onecat_stream_sync(g.stream) == ONECAT_OK, "sync");
    cudaMemcpy(d.data(), out, 320, cudaMemcpyDeviceToHost);
    std::vector<half> full(base.size());
    std::vector<int32_t> top(users * kSteps);
    for (int u = 0; u < users; ++u)
      for (int k = 0; k < kSteps; ++k) {
        const int before = k == 0 ? first[u] : d[u * kSteps + k - 1];
        const size_t row = static_cast<size_t>(u * kSteps + k) * kV;
        float best = -INFINITY;
        for (int v = 0; v < kV; ++v) {
          const float sc = bv[row + v] + ev[before] * hv[v];
          full[row + v] = __float2half(sc);
          if (sc > best) best = sc, top[u * kSteps + k] = v;
        }
        place[u * kSteps + k] = at[u] + k;
      }
    upload(g.logits, full.data(), full.size() * 2);
    upload(g.places, place.data(), place.size() * 4);
    ok(onecat_local_gumbel_argmax_fp16(g.logits, g.temps, g.seeds, g.places, kSteps, g.vals, g.ids,
                                       users * kSteps, kV, 0, g.stream) == ONECAT_OK, "kernel");
    ok(onecat_stream_sync(g.stream) == ONECAT_OK, "sync");
    cudaMemcpy(w.data(), g.ids, w.size() * 4, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < w.size(); ++i) same += w[i] == d[i], greedy += top[i] == d[i];
  }
  const int all = 40 * users * kSteps;
  std::printf("drafts, %d users, T=%.1f: %d of %d equal to the verify rows, %d are the argmax\n",
              users, t, same, all, greedy);
  ok(same == all && (t > 0.0f || greedy == all), "drafts and verify rows draw different words");
}

// Paths of `users` sequences through 16 candidates per step, against verify rows that see those
// 16 words alone with the same scores (multiples of 1/8 again).
void paths_match_verify_rows(Rig& g, int users, float t) {
  constexpr int kV = 43136, kSteps = 7, kTop = 16;
  const int rows = users * kSteps;
  uint32_t x = 88172645u + users;
  const auto rnd = [&] { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; };
  std::vector<half> before(static_cast<size_t>(kV) * 256, __float2half(0.0f)), after = before;
  std::vector<half> hidden(static_cast<size_t>(rows) * 256, __float2half(1.0f));
  std::vector<float> bv(kV), av(kV), ts(kRows, t);
  for (int v = 0; v < kV; ++v) {
    before[v * 256ll + 9] = __float2half(bv[v] = static_cast<float>(rnd() % 5) - 2.0f);
    after[v * 256ll + 9] = __float2half(av[v] = 0.125f * static_cast<float>(rnd() % 17));
  }
  half *pred = gpu<half>(before.size()), *succ = gpu<half>(after.size()), *h = gpu<half>(hidden.size());
  float *unary = gpu<float>(rows * kTop), *scores = gpu<float>(rows * kTop * kTop);
  int32_t *cand = gpu<int32_t>(rows * kTop), *first = gpu<int32_t>(users), *at = gpu<int32_t>(users);
  int32_t* path = gpu<int32_t>(rows);
  float* certainty = gpu<float>(rows);
  upload(pred, before.data(), before.size() * 2), upload(succ, after.data(), after.size() * 2);
  upload(h, hidden.data(), hidden.size() * 2), upload(g.temps, ts.data(), kRows * 4);
  int best = 0;
  for (int trial = 0; trial < 40; ++trial) {
    std::vector<uint64_t> sd(kRows);
    std::vector<int32_t> c(rows * kTop), a(users), p(users), d(rows), w(rows), top(rows), place(rows);
    std::vector<float> u(rows * kTop);
    for (int s = 0; s < users; ++s) sd[s] = rnd() * 4294967311ull, p[s] = rnd() % 400000, a[s] = rnd() % kV;
    for (int i = 0; i < rows * kTop; ++i) {  // 16 different words per row
      c[i] = (i % kTop) * (kV / kTop) + static_cast<int>(rnd() % (kV / kTop));
      u[i] = 0.125f * static_cast<float>(rnd() % 48);
    }
    upload(g.seeds, sd.data(), kRows * 8), upload(cand, c.data(), c.size() * 4);
    upload(first, a.data(), users * 4), upload(at, p.data(), users * 4), upload(unary, u.data(), u.size() * 4);
    OnecatSpecSelectorDesc m{};
    m.hidden_proj = h, m.unary_logits = unary, m.pred_table = pred, m.succ_table = succ;
    m.candidate_ids = cand, m.anchor_ids = first, m.out_scores = scores, m.out_draft_ids = path;
    m.batch_size = users, m.steps = kSteps, m.top_k = kTop, m.rank_dim = 256, m.vocab_size = kV;
    m.anchor_stride = 1, m.draw_temperatures = g.temps, m.draw_seeds = g.seeds, m.draw_positions = at;
    m.out_certainty = certainty;
    ok(onecat_spec_selector_score_and_walk_greedy(&m, g.stream) == ONECAT_OK, "path kernel");
    ok(onecat_stream_sync(g.stream) == ONECAT_OK, "sync");
    cudaMemcpy(d.data(), path, rows * 4, cudaMemcpyDeviceToHost);
    std::vector<float> sure(rows);
    cudaMemcpy(sure.data(), certainty, rows * 4, cudaMemcpyDeviceToHost);
    std::vector<half> full(static_cast<size_t>(rows) * kV, __float2half(-INFINITY));
    for (int r = 0; r < rows; ++r) {
      const int prev = r % kSteps == 0 ? a[r / kSteps] : d[r - 1];
      float high = -INFINITY;
      for (int i = r * kTop; i < (r + 1) * kTop; ++i) {
        const float sc = u[i] + bv[prev] * av[c[i]];
        full[static_cast<size_t>(r) * kV + c[i]] = __float2half(sc);
        if (sc > high) high = sc, top[r] = c[i];
      }
      double sum = 0.0;
      for (int i = r * kTop; i < (r + 1) * kTop; ++i) sum += std::exp(u[i] + bv[prev] * av[c[i]] - high);
      ok(sure[r] > 0.0f && sure[r] <= 1.0f, "certainty outside of (0, 1]");
      ok(t > 0.0f || std::fabs(sure[r] * sum - 1.0) < 1e-4, "certainty of the best word");
      place[r] = p[r / kSteps] + r % kSteps;
    }
    upload(g.logits, full.data(), full.size() * 2), upload(g.places, place.data(), rows * 4);
    ok(onecat_local_gumbel_argmax_fp16(g.logits, g.temps, g.seeds, g.places, kSteps, g.vals, g.ids, rows,
                                       kV, 0, g.stream) == ONECAT_OK, "kernel");
    ok(onecat_stream_sync(g.stream) == ONECAT_OK, "sync");
    cudaMemcpy(w.data(), g.ids, rows * 4, cudaMemcpyDeviceToHost);
    ok(w == d, "paths and verify rows draw different words");
    for (int r = 0; r < rows; ++r) best += top[r] == d[r];
  }
  std::printf("paths, %d users, T=%.1f: equal to the verify rows, %d of %d are the argmax\n", users, t,
              best, 40 * rows);
  ok(t > 0.0f ? best < 40 * rows : best == 40 * rows, "temperature");
  for (void* m : {static_cast<void*>(pred), static_cast<void*>(succ), static_cast<void*>(h),
                  static_cast<void*>(unary), static_cast<void*>(scores), static_cast<void*>(cand),
                  static_cast<void*>(first), static_cast<void*>(at), static_cast<void*>(path),
                  static_cast<void*>(certainty)}) cudaFree(m);
}

}  // namespace

int main() {
  Rig g;
  ok(onecat_session_create(0, &g.sess) == ONECAT_OK, "session");
  ok(onecat_stream_create(g.sess, 0, &g.stream) == ONECAT_OK, "stream");

  // Scores that fall slowly with rank, at scattered word IDs; the last 32 are masked.
  std::vector<float> scores(kVocab, -INFINITY);
  for (int i = 0; i < kVocab - 32; ++i)
    scores[(static_cast<int64_t>(i) * 50021) % (kVocab - 32)] =
        __half2float(__float2half(20.0f - 1.1f * std::log(1.0f + i)));

  g.load(scores, 0.0f, 3);
  const int top = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
  for (int32_t w : g.draw(7, 3)) ok(w == top, "temperature 0 is the argmax");

  g.load(scores, 1.0f, 1);
  std::vector<std::vector<int32_t>> whole;
  for (int s = 0; s < 20; ++s) whole.push_back(g.draw(s, 1));
  g.load(scores, 1.0f, 3);
  for (int s = 0; s < 20; ++s) ok(g.draw(s, 3) == whole[s], "same words for 1 and 3 shards");

  double worst = 0.0;
  for (const float t : {1.0f, 0.6f, 0.15f}) {
    g.load(scores, t, 1);
    double sum = 0.0, hi = *std::max_element(scores.begin(), scores.end());
    std::vector<double> p(kVocab);
    for (int v = 0; v < kVocab; ++v) sum += p[v] = std::exp((scores[v] - hi) / t);
    // Bins: the likeliest 63 words, then the rest split in 8 by word ID.
    std::vector<int> order(kVocab), bin(kVocab);
    for (int v = 0; v < kVocab; ++v) order[v] = v;
    std::partial_sort(order.begin(), order.begin() + 63, order.end(),
                      [&](int a, int b) { return p[a] > p[b]; });
    for (int v = 0; v < kVocab; ++v) bin[v] = 63 + v / (kVocab / 8);
    for (int i = 0; i < 63; ++i) bin[order[i]] = i;
    std::vector<double> want(71, 0.0), got(71, 0.0), pair(16, 0.0), coarse(4, 0.0);
    for (int v = 0; v < kVocab; ++v) want[bin[v]] += p[v] / sum;
    const auto quarter = [&](int b) { return b == 0 ? 0 : (b < 4 ? 1 : (b < 63 ? 2 : 3)); };
    for (int b = 0; b < 71; ++b) coarse[quarter(b)] += want[b];
    const int steps = 2500;
    double pairs = 0.0;
    for (int s = 0; s < steps; ++s) {
      const auto w = g.draw(1000 + s, 1);
      for (int r = 0; r < kRows; ++r) {
        ok(scores[w[r]] > -INFINITY, "masked word drawn");
        got[bin[w[r]]] += 1.0;
        if (r % 2 == 0) {
          pair[quarter(bin[w[r]]) * 4 + quarter(bin[w[r + 1]])] += 1.0;
          pairs += 1.0;
        }
      }
    }
    const double n = static_cast<double>(steps) * kRows;
    double chi = 0.0, rest_w = 0.0, rest_g = 0.0, chi2 = 0.0;
    int df = -1, df2 = -1;
    for (int b = 0; b < 71; ++b) {
      if (want[b] * n < 10.0) { rest_w += want[b] * n; rest_g += got[b]; continue; }
      chi += (got[b] - want[b] * n) * (got[b] - want[b] * n) / (want[b] * n);
      ++df;
    }
    if (rest_w >= 5.0) { chi += (rest_g - rest_w) * (rest_g - rest_w) / rest_w; ++df; }
    for (int i = 0; i < 16; ++i) {
      const double e = coarse[i / 4] * coarse[i % 4] * pairs;
      if (e < 10.0) continue;
      chi2 += (pair[i] - e) * (pair[i] - e) / e;
      ++df2;
    }
    const double z1 = chi_z(chi, df), z2 = chi_z(chi2, std::max(df2, 1));
    std::printf("T=%.2f p(top)=%.4f draws=%.0f words: chi2=%.1f df=%d z=%.2f | rows: chi2=%.1f df=%d z=%.2f\n",
                t, want[0], n, chi, df, z1, chi2, df2, z2);
    worst = std::max({worst, z1, z2});
  }
  ok(worst < 4.0, "word frequencies differ from softmax");

  for (const int users : {1, 2, 4, 9})
    for (const float t : {0.0f, 1.0f}) {
      drafts_match_verify_rows(g, users, t);
      paths_match_verify_rows(g, users, t);
    }

  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  g.load(scores, 1.0f, 3);
  const auto cs = static_cast<cudaStream_t>(nullptr);
  ok(onecat_stream_sync(g.stream) == ONECAT_OK, "sync");
  cudaEventRecord(a, cs);
  for (int i = 0; i < 200; ++i)
    onecat_local_gumbel_argmax_fp16(g.logits, g.temps, g.seeds, g.places, kPerSeq, g.vals, g.ids, 6,
                                    kVocab / 3, 0, g.stream);
  ok(onecat_stream_sync(g.stream) == ONECAT_OK, "sync");
  cudaEventRecord(b, cs);
  cudaEventSynchronize(b);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, a, b);
  std::printf("6 rows of %d words: %.1f us\n", kVocab / 3, ms * 1000.0f / 200.0f);
  std::printf("PASS\n");
  return 0;
}
