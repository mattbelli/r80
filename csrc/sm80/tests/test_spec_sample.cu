// SPDX-License-Identifier: Apache-2.0
// onecat_spec_sample_draft / _verify against a host copy of the Rust samplers
// (mtp_stochastic.rs, leviathan.rs): same words and same q on random lists with ties,
// gaps and odd settings; the coverage flag against whole vocabularies; and the
// distribution of the first word over a million seeds. `bench` prints times.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <vector>

#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"
#include "sm8_test_util.cuh"

namespace {

using namespace sm8_test;
using Params = OnecatSpecSampleParams;
constexpr int kList = ONECAT_SPEC_SAMPLE_LIST;
constexpr float kInf = std::numeric_limits<float>::infinity();

// ---- Host copy of the Rust code, same names and order of operations ----

uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

struct Dist {
  std::vector<int> ids;
  std::vector<float> probs;
};

using Lists = std::vector<std::vector<std::pair<float, int>>>;  // per rank, best first

// filter_sorted_candidates (keep = 64) and merge_filter_sample_draft_row (keep = 32).
Dist host_filter(const Lists& lists, const Params& p, int keep) {
  std::vector<size_t> cur(lists.size(), 0);
  std::vector<float> val;
  std::vector<int> id;
  while (int(val.size()) < keep) {
    int best = -1;
    for (size_t r = 0; r < lists.size(); ++r) {
      if (cur[r] >= lists[r].size()) continue;
      const auto [v, w] = lists[r][cur[r]];
      if (w < 0 || !std::isfinite(v)) continue;
      if (best < 0) {
        best = int(r);
        continue;
      }
      const auto [bv, bw] = lists[best][cur[best]];
      if (v > bv || (v == bv && w < bw)) best = int(r);
    }
    if (best < 0) break;
    val.push_back(lists[best][cur[best]].first);
    id.push_back(lists[best][cur[best]].second);
    ++cur[best];
  }
  const int n = int(val.size());
  if (n == 0) return {{0}, {1.0f}};
  const float raw = p.temperature > 0.0f ? 1.0f / p.temperature : 1.0f;
  const bool greedy = std::isnan(p.temperature) || p.temperature <= 0.0f || !std::isfinite(raw);
  const int eff = p.top_k > 0 && p.top_k < n ? p.top_k : n;
  if (greedy || eff == 1) return {{id[0]}, {1.0f}};
  std::vector<float> w(eff);
  float sum = 0.0f;
  for (int i = 0; i < eff; ++i) {
    float x = std::exp((val[i] - val[0]) * raw);
    if (p.min_p > 0.0f && i > 0 && x < p.min_p) x = 0.0f;
    w[i] = x;
    sum += x;
  }
  if (p.top_p > 0.0f && p.top_p < 1.0f && sum > 0.0f) {
    const float inv = 1.0f / sum;
    float cum = 0.0f;
    for (int i = 0; i < eff; ++i) {
      if (w[i] <= 0.0f) continue;
      const bool stay = i == 0 || cum < p.top_p || (val[i] == val[i - 1] && w[i - 1] > 0.0f);
      cum += w[i] * inv;
      if (!stay) w[i] = 0.0f;
    }
  }
  Dist d;
  double total = 0.0;
  for (int i = 0; i < eff; ++i)
    if (w[i] > 0.0f) {
      d.ids.push_back(id[i]);
      d.probs.push_back(w[i]);
      total += double(w[i]);
    }
  const double inv = 1.0 / total;
  for (float& x : d.probs) x = float(double(x) * inv);
  return d;
}

int host_draft(const Dist& q, const Params& p, int step) {
  const uint64_t seed = (p.round_seed ^ 0xD4AF75EED0000001ull) + uint64_t(step) * 0x9E3779B97F4A7C15ull;
  const float u = float(uint32_t(splitmix64(seed) >> 40)) * (1.0f / 16777216.0f);
  float acc = 0.0f;
  for (size_t i = 0; i < q.ids.size(); ++i) {
    acc += q.probs[i];
    if (u < acc) return q.ids[i];
  }
  return q.ids.back();
}

double uniform(uint64_t s) { return double(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0); }

double prob_of(const Dist& d, int id) {
  for (size_t i = 0; i < d.ids.size(); ++i)
    if (d.ids[i] == id) return double(d.probs[i]);
  return 0.0;
}

int categorical(const Dist& d, double u) {
  double acc = 0.0;
  for (size_t i = 0; i < d.ids.size(); ++i) {
    acc += double(d.probs[i]);
    if (u < acc) return d.ids[i];
  }
  return d.ids.back();
}

int host_verify(const Dist& t, const Dist* q, int draft, const Params& p, int j) {
  const uint64_t base = p.round_seed ^ p.request_seed;
  const uint64_t seed = p.request_seed ^ (base + uint64_t(j) * 0x9E3779B97F4A7C15ull);
  if (q == nullptr) return categorical(t, uniform(seed ^ 0xA55E77109B3C2F1Dull));
  if (std::isnan(p.temperature) || p.temperature <= 0.0f || p.top_k == 1) return t.ids[0];
  const double pd = prob_of(t, draft), qd = prob_of(*q, draft);
  if (qd > 0.0 && (pd >= qd || uniform(seed ^ 0xA55E77109B3C2F1Dull) * qd < pd)) return draft;
  const double u = uniform(seed ^ 0x52E5A3174D8F9C2Bull);
  double z = 0.0;
  for (size_t i = 0; i < t.ids.size(); ++i) z += std::max(0.0, t.probs[i] - prob_of(*q, t.ids[i]));
  if (z <= 0.0) return categorical(t, u);
  double acc = 0.0;
  int word = t.ids[0];
  for (size_t i = 0; i < t.ids.size(); ++i) {
    const double d = double(t.probs[i]) - prob_of(*q, t.ids[i]);
    if (d > 0.0) {
      word = t.ids[i];
      acc += d;
      if (u * z < acc) break;
    }
  }
  return word;
}

// ---- Device side ----

struct Batch {
  int tp, rows;  // rows of ranked lists
  std::vector<uint32_t> raw;
  Batch(int tp_, int rows_) : tp(tp_), rows(rows_), raw(size_t(tp_) * rows_ * 2 * kList) {}
  void set(int row, const Lists& l) {
    for (int r = 0; r < tp; ++r)
      for (int i = 0; i < kList; ++i) {
        const float v = i < int(l[r].size()) ? l[r][i].first : -kInf;
        const int id = i < int(l[r].size()) ? l[r][i].second : -1;
        const size_t block = size_t(rows) * kList;
        std::memcpy(&raw[r * 2 * block + size_t(row) * kList + i], &v, 4);
        std::memcpy(&raw[(r * 2 + 1) * block + size_t(row) * kList + i], &id, 4);
      }
  }
};

template <typename T>
std::vector<T> get(const DevBuf& b, size_t n) {
  std::vector<T> v(n);
  check_cuda(cudaMemcpy(v.data(), b.p, n * sizeof(T), cudaMemcpyDeviceToHost), "get");
  return v;
}

struct Round {
  int tp, rows, k;
  DevBuf ranked, vranked, params, tok, drafts, qi, qp, out, unc;
  Round(int tp_, int rows_, int k_)
      : tp(tp_), rows(rows_), k(k_), ranked(size_t(tp_) * rows_ * 2 * kList * 4),
        vranked(size_t(tp_) * rows_ * (k_ + 1) * 2 * kList * 4), params(size_t(rows_) * sizeof(Params)),
        tok(size_t(rows_) * 4), drafts(size_t(rows_) * k_ * 4), qi(size_t(rows_) * k_ * kList * 4),
        qp(size_t(rows_) * k_ * kList * 4), out(size_t(rows_) * (k_ + 1) * 4),
        unc(size_t(rows_) * (k_ + 1) * 4) {}
  void draft(OnecatStream st, int step) {
    const OnecatSpecSampleDraftDesc d{ranked.p, static_cast<const Params*>(params.p),
                                      static_cast<int32_t*>(tok.p), static_cast<int32_t*>(qi.p),
                                      static_cast<float*>(qp.p), tp, rows, k, step};
    check_ok(onecat_spec_sample_draft(&d, st), "draft");
  }
  void verify(OnecatStream st, float margin) {
    const OnecatSpecSampleVerifyDesc d{vranked.p, static_cast<const Params*>(params.p),
                                       static_cast<const int32_t*>(drafts.p),
                                       static_cast<const int32_t*>(qi.p),
                                       static_cast<const float*>(qp.p), static_cast<int32_t*>(out.p),
                                       static_cast<int32_t*>(unc.p), margin, tp, rows, k};
    check_ok(onecat_spec_sample_verify(&d, st), "verify");
  }
};

// Random lists: `near` shares most words with it, scores moved a little.
Lists random_lists(std::mt19937_64& g, int tp, const Lists* near) {
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  Lists l(tp);
  const int style = int(g() % 8);
  const float gap = style < 3 ? 0.05f : style < 6 ? 0.5f : 3.0f;
  for (int r = 0; r < tp; ++r) {
    std::map<int, float> have;
    if (near != nullptr)
      for (auto [v, id] : (*near)[r])
        if (id >= 0 && u(g) < 0.9f) have[id] = v + (u(g) - 0.5f) * 1.5f;
    float v = 12.0f - 4.0f * u(g);
    while (int(have.size()) < kList) {
      const int id = r * 1000 + int(g() % 900);
      if (!have.count(id)) have[id] = v;
      v -= gap * u(g);
    }
    for (auto [id, s] : have) l[r].push_back({style % 2 ? std::round(s * 8.0f) / 8.0f : s, id});
    std::sort(l[r].begin(), l[r].end(), [](auto a, auto b) {
      return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    l[r].resize(kList);
    const int cut = g() % 6 == 0 ? int(g() % kList) : kList;  // short lists end with -inf / -1
    for (int i = cut; i < kList; ++i) l[r][i] = {-kInf, -1};
  }
  return l;
}

Params random_params(std::mt19937_64& g) {
  const float t[] = {0.0f, 0.3f, 0.7f, 1.0f, 1.0f, 1.0f, 1.5f, NAN, 1e-40f, -1.0f};
  const float tp[] = {1.0f, 1.0f, 0.95f, 0.5f, 0.0f};
  const float mp[] = {0.005f, 0.005f, 0.0f, 0.1f, 0.05f};
  const int tk[] = {-1, 0, 0, 1, 5, 32, 40, 64};
  return {t[g() % 10], tp[g() % 5], mp[g() % 5], tk[g() % 8], g(), g()};
}

int run_random(OnecatStream st, int tp, int k, uint64_t seed) {
  constexpr int kRows = 1500;
  std::mt19937_64 g(seed);
  Round rd(tp, kRows, k);
  std::vector<Params> par(kRows);
  for (auto& p : par) p = random_params(g);
  rd.params.put(par.data());
  std::vector<Lists> dl(size_t(kRows) * k);
  std::vector<int> drafts(size_t(kRows) * k);
  int bad_word = 0, bad_q = 0, bad_flag = 0, kept = 0, total = 0;
  std::vector<Dist> q(size_t(kRows) * k);
  for (int s = 0; s < k; ++s) {
    Batch b(tp, kRows);
    for (int r = 0; r < kRows; ++r) {
      dl[size_t(r) * k + s] = random_lists(g, tp, nullptr);
      b.set(r, dl[size_t(r) * k + s]);
    }
    rd.ranked.put(b.raw.data());
    rd.draft(st, s);
    check_ok(onecat_stream_sync(st), "sync");
    const auto t = get<int>(rd.tok, kRows);
    for (int r = 0; r < kRows; ++r) drafts[size_t(r) * k + s] = t[r];
  }
  const auto qi = get<int>(rd.qi, size_t(kRows) * k * kList);
  const auto qp = get<float>(rd.qp, size_t(kRows) * k * kList);
  Batch vb(tp, kRows * (k + 1));
  std::vector<Lists> vl(size_t(kRows) * (k + 1));
  for (int r = 0; r < kRows; ++r)
    for (int s = 0; s <= k; ++s) {
      if (s < k) {
        const size_t at = size_t(r) * k + s;
        q[at] = host_filter(dl[at], par[r], kList);
        bad_word += host_draft(q[at], par[r], s) != drafts[at];
        for (int i = 0; i < kList; ++i) {
          const int id = i < int(q[at].ids.size()) ? q[at].ids[i] : -1;
          const float pr = i < int(q[at].ids.size()) ? q[at].probs[i] : 0.0f;
          bad_q += qi[at * kList + i] != id || std::fabs(qp[at * kList + i] - pr) > 2e-6f;
        }
      }
      vl[size_t(r) * (k + 1) + s] = random_lists(g, tp, s < k ? &dl[size_t(r) * k + s] : nullptr);
      vb.set(r * (k + 1) + s, vl[size_t(r) * (k + 1) + s]);
    }
  rd.vranked.put(vb.raw.data());
  rd.drafts.put(drafts.data());
  rd.verify(st, 0.25f);
  check_ok(onecat_stream_sync(st), "sync");
  const auto out = get<int>(rd.out, size_t(kRows) * (k + 1));
  const auto unc = get<int>(rd.unc, size_t(kRows) * (k + 1));
  for (int r = 0; r < kRows; ++r)
    for (int s = 0; s <= k; ++s) {
      const size_t at = size_t(r) * (k + 1) + s;
      const Dist t = host_filter(vl[at], par[r], 64);
      const int d = s < k ? drafts[size_t(r) * k + s] : -1;
      const int want = host_verify(t, s < k ? &q[size_t(r) * k + s] : nullptr, d, par[r], s);
      bad_word += out[at] != want;
      kept += s < k && out[at] == d;
      total += s < k;
      bad_flag += unc[at] != 0 && unc[at] != 1;
    }
  const bool ok = bad_word <= 1 && bad_q <= 1 && bad_flag == 0;
  std::printf("[%s] %d ranks, %d drafts, %d sequences: %d different words, %d different q entries, "
              "%.0f%% of the drafts kept\n", ok ? "PASS" : "FAIL", tp, k, kRows, bad_word, bad_q,
              100.0 * kept / total);
  return ok ? 0 : 1;
}

// Whole vocabularies: each rank lists the 32 words with the best NOISY scores (error up to
// the margin) but gives exact scores. A covered row must hold every word that survives.
int run_coverage(OnecatStream st, float margin) {
  constexpr int kRows = 3000, kVocab = 1200, tp = 2;
  std::mt19937_64 g(99);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  Round rd(tp, kRows, 1);
  std::vector<Params> par(kRows);
  std::vector<std::vector<float>> full(size_t(kRows) * 2);
  Batch b(tp, kRows * 2), d(tp, kRows);
  for (int r = 0; r < kRows; ++r) {
    par[r] = random_params(g);
    if (std::isnan(par[r].temperature) || par[r].temperature < 0.1f) par[r].temperature = 1.0f;
    for (int s = 0; s < 2; ++s) {
      auto& f = full[size_t(r) * 2 + s];
      f.resize(kVocab);
      const float spread = 1.0f + 5.0f * u(g);
      for (float& v : f) v = -spread * std::log(1e-6f + u(g)) * 0.7f;
      Lists l(tp);
      for (int k = 0; k < tp; ++k) {
        std::vector<std::pair<float, int>> scan;
        for (int i = k * kVocab / 2; i < (k + 1) * kVocab / 2; ++i)
          scan.push_back({f[i] + (u(g) - 0.5f) * margin, i});  // two words differ by <= margin
        std::sort(scan.begin(), scan.end(), std::greater<>());
        scan.resize(kList);
        for (auto [v, i] : scan) l[k].push_back({f[i], i});
        std::sort(l[k].begin(), l[k].end(), [](auto x, auto y) {
          return x.first > y.first || (x.first == y.first && x.second < y.second);
        });
      }
      b.set(r * 2 + s, l);
      if (s == 0) d.set(r, l);
    }
  }
  rd.params.put(par.data());
  rd.ranked.put(d.raw.data());
  rd.vranked.put(b.raw.data());
  rd.draft(st, 0);
  check_cuda(cudaMemcpy(rd.drafts.p, rd.tok.p, rd.tok.bytes, cudaMemcpyDeviceToDevice), "drafts");
  rd.verify(st, margin);
  check_ok(onecat_stream_sync(st), "sync");
  const auto unc = get<int>(rd.unc, size_t(kRows) * 2);
  int covered = 0, wrong = 0, should = 0;
  for (int at = 0; at < kRows * 2; ++at) {
    const Params& p = par[at / 2];
    const auto& f = full[at];
    std::vector<int> o(kVocab);
    std::iota(o.begin(), o.end(), 0);
    std::sort(o.begin(), o.end(), [&](int x, int y) { return f[x] > f[y] || (f[x] == f[y] && x < y); });
    int need = p.top_k > 0 ? std::min(p.top_k, kVocab) : kVocab;
    if (p.min_p > 0.0f)
      while (need > 1 && std::exp((f[o[need - 1]] - f[o[0]]) / p.temperature) < p.min_p) --need;
    if (p.top_k == 1) need = 1;
    bool have = need <= 64;
    for (int i = 0; i < need && have; ++i) {
      bool in = false;
      const size_t block = size_t(kRows) * 2 * kList;
      for (int j = 0; j < kList; ++j)
        for (int r = 0; r < tp; ++r) in |= int(b.raw[(r * 2 + 1) * block + size_t(at) * kList + j]) == o[i];
      have = in;
    }
    should += have;
    covered += unc[at] == 0;
    wrong += unc[at] == 0 && !have;
  }
  const bool ok = wrong == 0 && covered > kRows / 4;
  std::printf("[%s] coverage flag, margin %.2f: %d of %d rows complete, %d certified, %d certified wrongly\n",
              ok ? "PASS" : "FAIL", margin, should, kRows * 2, covered, wrong);
  return ok ? 0 : 1;
}

// First word of a round over many seeds: must follow p, whatever q is.
int run_distribution(OnecatStream st) {
  constexpr int kRows = 32768, kPasses = 32;
  std::mt19937_64 g(7);
  Lists dl = random_lists(g, 2, nullptr);
  Lists tl = random_lists(g, 2, &dl);
  for (auto* l : {&dl, &tl})
    for (int r = 0; r < 2; ++r)
      for (int i = 0; i < kList; ++i) (*l)[r][i] = {10.0f - 0.35f * i - 0.2f * r, (*l)[r][i].second < 0 ? -1 : (*l)[r][i].second};
  std::swap(tl[0][0].second, tl[0][3].second);  // the draft is wrong about the best words
  std::swap(tl[1][1].second, tl[1][5].second);
  const Params base{1.1f, 0.97f, 0.005f, 0, 1234567u, 0};
  Round rd(2, kRows, 1);
  Batch d(2, kRows), v(2, kRows * 2);
  for (int r = 0; r < kRows; ++r) {
    d.set(r, dl);
    v.set(r * 2, tl);
    v.set(r * 2 + 1, dl);
  }
  rd.ranked.put(d.raw.data());
  rd.vranked.put(v.raw.data());
  std::map<int, int64_t> seen;
  int64_t kept = 0;
  for (int pass = 0; pass < kPasses; ++pass) {
    std::vector<Params> par(kRows, base);
    for (int r = 0; r < kRows; ++r) par[r].round_seed = uint64_t(pass) * kRows + r;
    rd.params.put(par.data());
    rd.draft(st, 0);
    check_cuda(cudaMemcpy(rd.drafts.p, rd.tok.p, rd.tok.bytes, cudaMemcpyDeviceToDevice), "drafts");
    rd.verify(st, 0.0f);
    check_ok(onecat_stream_sync(st), "sync");
    const auto out = get<int>(rd.out, size_t(kRows) * 2);
    const auto dr = get<int>(rd.drafts, kRows);
    for (int r = 0; r < kRows; ++r) {
      ++seen[out[size_t(r) * 2]];
      kept += out[size_t(r) * 2] == dr[r];
    }
  }
  const Dist p = host_filter(tl, base, 64), q = host_filter(dl, base, 32);
  const double n = double(kRows) * kPasses;
  double tv = 0.0, chi = 0.0, overlap = 0.0;
  int64_t inside = 0;
  for (size_t i = 0; i < p.ids.size(); ++i) {
    const double c = double(seen[p.ids[i]]), e = n * p.probs[i];
    tv += 0.5 * std::fabs(c - e) / n;
    chi += (c - e) * (c - e) / e;
    overlap += std::min(double(p.probs[i]), prob_of(q, p.ids[i]));
    inside += seen[p.ids[i]];
  }
  const double dof = double(p.ids.size()) - 1.0, z = (chi - dof) / std::sqrt(2.0 * dof);
  const double keep = double(kept) / n;
  const bool ok = inside == int64_t(n) && z < 4.0 && std::fabs(keep - overlap) < 2e-3;
  std::printf("[%s] first word over %.0f seeds, %zu possible words: distance to p %.1e, chi-square %.1f for %.0f "
              "degrees (z = %.1f), drafts kept %.4f, best possible %.4f\n", ok ? "PASS" : "FAIL", n,
              p.ids.size(), tv, chi, dof, z, keep, overlap);
  return ok ? 0 : 1;
}

void bench(OnecatStream st) {
  std::mt19937_64 g(3);
  for (int rows : {1, 2}) {
    Round rd(2, rows, 3);
    std::vector<Params> par(rows, Params{1.0f, 1.0f, 0.005f, 0, 1, 2});
    rd.params.put(par.data());
    Batch d(2, rows), v(2, rows * 4);
    for (int r = 0; r < rows * 4; ++r) {
      const Lists l = random_lists(g, 2, nullptr);
      if (r < rows) d.set(r, l);
      v.set(r, l);
    }
    rd.ranked.put(d.raw.data());
    rd.vranked.put(v.raw.data());
    auto time_us = [&](auto fn) {
      double best = 1e30;
      for (int t = 0; t < 5; ++t) {
        check_ok(onecat_stream_sync(st), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) fn();
        check_ok(onecat_stream_sync(st), "sync");
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 200);
      }
      return best * 1e6;
    };
    const double a = time_us([&] { rd.draft(st, 0); }), b = time_us([&] { rd.verify(st, 1.0f); });
    std::printf("%d sequences: draft draw %.1f us, verify of 4 rows each %.1f us (launch included)\n", rows, a, b);
  }
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess;
  OnecatStream st;
  check_ok(onecat_session_create(0, &sess), "session");
  check_ok(onecat_stream_create(sess, 0, &st), "stream");
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    bench(st);
    return 0;
  }
  int bad = 0;
  for (int tp : {1, 2, 3, 8}) bad += run_random(st, tp, tp == 2 ? 3 : 2, 1000 + tp);
  bad += run_random(st, 2, 7, 5);
  bad += run_coverage(st, 0.5f) + run_coverage(st, 1.0f);
  bad += run_distribution(st);
  std::printf("%s test_spec_sample\n", bad ? "[FAIL]" : "[PASS]");
  return bad ? 1 : 0;
}
