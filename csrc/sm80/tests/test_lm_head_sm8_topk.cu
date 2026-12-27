// SPDX-License-Identifier: Apache-2.0
// onecat_lm_head_sm8_topk against an FP64 CPU pass over the same SM8 planes:
// exact scores and order, padding rows, id offsets, repeatability; plus
// onecat_local_topk_fp16 and onecat_local_argmax_fp16 against a CPU sort; and a
// short word list (copied rows, 4-bit scores) against decoded 4-bit rows.
// `test_lm_head_sm8_topk bench` prints times at a real vocabulary size (1.7 GB),
// `test_lm_head_sm8_topk short` times short lists of growing size (0.2 GB).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

#include "onecat/ops_gemm.h"
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"
#include "sm8_test_util.cuh"

namespace {

using namespace sm8_test;

struct Head {
  int n, k, planes;
  std::vector<double> value;  // [n, k]
  std::vector<std::unique_ptr<DevBuf>> own;
  const void* w[2] = {nullptr, nullptr};
  const void* s[2] = {nullptr, nullptr};
  void* scan_w = nullptr;
  void* scan_s = nullptr;

  void* keep(size_t bytes, const void* h) {
    own.push_back(std::make_unique<DevBuf>(bytes));
    if (h != nullptr) own.back()->put(h);
    return own.back()->p;
  }

  Head(OnecatStream st, int n_, int k_, int planes_, uint32_t seed)
      : n(n_), k(k_), planes(planes_), value(size_t(n_) * k_, 0.0) {
    for (int q = 0; q < planes; ++q) {
      const Plane p = make_plane(n, k, q == 0 ? 0.05f : 0.0004f, seed + q);
      for (size_t i = 0; i < value.size(); ++i) value[i] += p.value[i];
      w[q] = keep(p.q.size(), p.q.data());
      s[q] = keep(p.s.size() * 2, p.s.data());
    }
    scan_w = keep(size_t(n) * k / 2, nullptr);
    scan_s = keep(size_t(n) * k / 64, nullptr);
    check_ok(onecat_lm_head_sm8_scan_pack(w, s, planes, scan_w, scan_s, n, k, st),
             "scan_pack");
  }
};

int run_head(OnecatStream st, const Head& h, int m, int top_k, int valid, int offset) {
  uint32_t seed = 991u + m * 7u + top_k;
  std::vector<half> x(size_t(m) * h.k);
  for (auto& v : x) v = __float2half(gauss(seed) * 1.3f);
  DevBuf dx(x.size() * 2);
  dx.put(x.data());
  size_t ws_bytes = 0;
  check_ok(onecat_lm_head_sm8_topk_workspace_bytes(m, h.n, h.k, &ws_bytes), "ws");
  // The workspace is shared scratch in the engine: start from garbage.
  DevBuf ws(ws_bytes), ov(size_t(m) * top_k * 4), oi(size_t(m) * top_k * 4);
  OnecatLmHeadSm8TopkDesc d{};
  d.input = dx.p;
  d.scan_weight = h.scan_w;
  d.scan_scales = h.scan_s;
  for (int q = 0; q < h.planes; ++q) {
    d.weight[q] = h.w[q];
    d.scales[q] = h.s[q];
  }
  d.out_vals = static_cast<float*>(ov.p);
  d.out_ids = static_cast<int32_t*>(oi.p);
  d.workspace = ws.p;
  d.workspace_bytes = ws_bytes;
  d.m = m;
  d.n = h.n;
  d.k = h.k;
  d.top_k = top_k;
  d.id_offset = offset;
  d.valid_rows = valid;
  std::vector<float> v[2];
  std::vector<int32_t> id[2];
  for (int pass = 0; pass < 2; ++pass) {
    check_cuda(cudaMemset(ws.p, pass ? 0xFF : 0x7B, ws_bytes), "dirty ws");
    v[pass].resize(size_t(m) * top_k);
    id[pass].resize(size_t(m) * top_k);
    check_ok(onecat_lm_head_sm8_topk(&d, st), "topk");
    check_ok(onecat_stream_sync(st), "sync");
    check_cuda(cudaMemcpy(v[pass].data(), ov.p, ov.bytes, cudaMemcpyDeviceToHost), "v");
    check_cuda(cudaMemcpy(id[pass].data(), oi.p, oi.bytes, cudaMemcpyDeviceToHost), "i");
  }
  const bool repeat = id[0] == id[1] && std::memcmp(v[0].data(), v[1].data(),
                                                    v[0].size() * 4) == 0;
  const int live = valid > 0 ? valid : h.n;
  std::vector<int> bad(16, 0);
  std::vector<double> worst(16, 0.0);
  std::vector<std::thread> pool;
  for (int t = 0; t < 16; ++t)
    pool.emplace_back([&, t] {
      std::vector<double> y(live);
      std::vector<int> order(live);
      for (int r = t; r < m; r += 16) {
        for (int i = 0; i < live; ++i) {
          double a = 0.0;
          for (int c = 0; c < h.k; ++c)
            a += h.value[size_t(i) * h.k + c] * double(__half2float(x[size_t(r) * h.k + c]));
          y[i] = a;
        }
        std::iota(order.begin(), order.end(), 0);
        const int sure = std::min(top_k, 8);  // deeper ranks may miss the scan's cut
        std::partial_sort(order.begin(), order.begin() + sure, order.end(),
                          [&](int a, int b) { return y[a] > y[b]; });
        float prev = std::numeric_limits<float>::infinity();
        for (int i = 0; i < top_k; ++i) {
          const float got = v[0][size_t(r) * top_k + i];
          const int row = id[0][size_t(r) * top_k + i] - offset;
          if (row < 0 || row >= live || got > prev || (i < sure && row != order[i])) {
            ++bad[t];
            continue;
          }
          prev = got;
          worst[t] = std::max(worst[t], std::fabs(got - y[row]) / std::fabs(y[order[0]]));
        }
      }
    });
  for (auto& th : pool) th.join();
  const int wrong = std::accumulate(bad.begin(), bad.end(), 0);
  const double err = *std::max_element(worst.begin(), worst.end());
  const bool ok = repeat && wrong == 0 && err < 2e-6;
  std::printf("[%s] head n=%-6d k=%-5d planes=%d m=%-3d top_k=%-2d valid=%-6d wrong=%d "
              "score err %.1e repeat=%d\n",
              ok ? "PASS" : "FAIL", h.n, h.k, h.planes, m, top_k, live, wrong, err, repeat);
  return ok ? 0 : 1;
}

// Score of one row of a 4-bit copy, decoded on the host from the layout comment.
double scan_score(const std::vector<uint32_t>& code, const std::vector<half>& scale, int n,
                  int k, int row, const half* x) {
  const int tile = row >> 6, g = row & 7, word = 2 * ((row >> 4) & 3) + ((row >> 3) & 1);
  double sum = 0.0;
  for (int grp = 0; grp < k / 128; ++grp) {
    double part = 0.0;
    for (int i = 0; i < 16; ++i) {
      const uint32_t u = code[((size_t(4) * grp + (i >> 2)) * n + tile * 64 +
                               2 * (4 * g + (i & 3))) * 4 + word];
      for (int e = 0; e < 2; ++e)
        for (int j = 0; j < 4; ++j) {
          const int at = 4 * (2 * e + (j >> 1)) + 16 * (j & 1);
          const int input = grp * 128 + (2 * (i >> 2) + e) * 16 + 2 * (i & 3) + (j & 1) +
                            8 * (j >> 1);
          const double mag = double((u >> at) & 7u);
          part += ((u >> ((at + 15) & 31)) & 1u ? -mag : mag) * __half2float(x[input]);
        }
    }
    sum += part * __half2float(scale[(size_t(grp) * (n >> 3) + tile * 8 + g) * 8 + word]);
  }
  return sum;
}

// A short list holds copied rows in random order plus empty rows. Its answer must be
// the true ranking of its 4-bit scores, and bit-equal to the full copy for every word.
int run_short(OnecatStream st, const Head& h, int n_short, int empty, int m, int top_k) {
  uint32_t seed = 77u + n_short + m;
  std::vector<half> x(size_t(m) * h.k);
  for (auto& v : x) v = __float2half(gauss(seed) * 1.3f);
  DevBuf dx(x.size() * 2), sw(size_t(n_short) * h.k / 2), ss(size_t(n_short) * h.k / 64),
      ids(size_t(n_short) * 4), all(size_t(h.n) * 4), ov(size_t(m) * 32 * 4), oi(size_t(m) * 32 * 4);
  dx.put(x.data());
  check_cuda(cudaMemset(sw.p, 0x7B, sw.bytes), "dirty codes");
  check_cuda(cudaMemset(ss.p, 0xFF, ss.bytes), "NaN scales: empty rows have no score");
  size_t wb = 0;
  check_ok(onecat_lm_head_sm8_topk_workspace_bytes(m, h.n, h.k, &wb), "ws");
  DevBuf ws(wb);
  check_cuda(cudaMemset(ws.p, 0x7B, wb), "dirty ws");
  auto rank = [&](const void* w, const void* s, const DevBuf& rows, int n, int top,
                  std::vector<float>& v, std::vector<int32_t>& id) {
    const OnecatLmHeadScanTopkDesc d{dx.p, w, s, static_cast<const int32_t*>(rows.p),
                                     static_cast<float*>(ov.p), static_cast<int32_t*>(oi.p),
                                     ws.p, wb, m, n, h.k, top};
    check_ok(onecat_lm_head_scan_topk(&d, st), "scan_topk");
    check_ok(onecat_stream_sync(st), "sync");
    v.resize(size_t(m) * top);
    id.resize(size_t(m) * top);
    check_cuda(cudaMemcpy(v.data(), ov.p, v.size() * 4, cudaMemcpyDeviceToHost), "v");
    check_cuda(cudaMemcpy(id.data(), oi.p, id.size() * 4, cudaMemcpyDeviceToHost), "i");
  };
  std::vector<int32_t> every(h.n);
  std::iota(every.begin(), every.end(), 0);
  all.put(every.data());
  std::vector<float> fv, v;
  std::vector<int32_t> fi, id;
  rank(h.scan_w, h.scan_s, all, h.n, 32, fv, fi);
  // Shuffle, then move every full-copy winner of the even tokens into the list.
  for (int i = h.n - 1; i > 0; --i) std::swap(every[i], every[next(seed) % (i + 1)]);
  std::stable_partition(every.begin(), every.end(), [&](int r) {
    for (int t = 0; t < m; t += 2)
      if (std::find(&fi[size_t(t) * 32], &fi[size_t(t) * 32] + 32, r) != &fi[size_t(t) * 32] + 32)
        return true;
    return false;
  });
  const int used = n_short - empty;
  std::vector<int> slot(n_short);
  std::iota(slot.begin(), slot.end(), 0);
  for (int i = n_short - 1; i > 0; --i) std::swap(slot[i], slot[next(seed) % (i + 1)]);
  std::vector<int32_t> pairs, row_ids(n_short, -1);
  for (int i = 0; i < used; ++i) {
    pairs.push_back(every[i]);
    pairs.push_back(slot[i]);
    row_ids[slot[i]] = every[i];
  }
  DevBuf dp(pairs.size() * 4);
  dp.put(pairs.data());
  ids.put(row_ids.data());
  const OnecatLmHeadScanCopyDesc c{h.scan_w, h.scan_s, sw.p, ss.p,
                                   static_cast<const int32_t*>(dp.p), h.n, n_short, h.k, used};
  check_ok(onecat_lm_head_scan_copy_rows(&c, st), "copy_rows");
  rank(sw.p, ss.p, ids, n_short, top_k, v, id);
  std::vector<uint32_t> code(size_t(h.n) * h.k / 8);
  std::vector<half> scale(size_t(h.n) * h.k / 128);
  check_cuda(cudaMemcpy(code.data(), h.scan_w, code.size() * 4, cudaMemcpyDeviceToHost), "codes");
  check_cuda(cudaMemcpy(scale.data(), h.scan_s, scale.size() * 2, cudaMemcpyDeviceToHost), "scales");
  int wrong = 0, compared = 0;
  double worst = 0.0;
  for (int t = 0; t < m; ++t) {
    std::vector<double> y(used);
    double top = 0.0;
    for (int i = 0; i < used; ++i) {
      y[i] = scan_score(code, scale, h.n, h.k, every[i], &x[size_t(t) * h.k]);
      top = std::max(top, std::fabs(y[i]));
    }
    std::vector<double> sorted(y);
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    for (int i = 0; i < top_k; ++i) {
      const float got = v[size_t(t) * top_k + i];
      const int word = id[size_t(t) * top_k + i];
      if (i >= used) {
        wrong += word != -1;
        continue;
      }
      const auto at = std::find(every.begin(), every.begin() + used, word);
      if (at == every.begin() + used) {
        ++wrong;
        continue;
      }
      worst = std::max(worst, std::fabs(got - y[at - every.begin()]) / top);
      wrong += std::fabs(got - sorted[i]) > 2e-3 * top || (i > 0 && got > v[size_t(t) * top_k + i - 1]);
      for (int j = 0; j < 32; ++j)
        if (fi[size_t(t) * 32 + j] == word) {
          ++compared;
          wrong += fv[size_t(t) * 32 + j] != got;
        }
    }
    // The list was filled with the full copy's winners of the even tokens first.
    if (t % 2 == 0 && used >= 32 * ((m + 1) / 2))
      for (int i = 0; i < top_k; ++i) wrong += v[size_t(t) * top_k + i] != fv[size_t(t) * 32 + i];
  }
  const bool ok = wrong == 0 && worst < 2e-3 && compared > 0;
  std::printf("[%s] short list n=%-5d of %-6d empty=%-4d k=%-5d m=%-3d top_k=%-2d wrong=%d score err %.1e, "
              "%d words bit-equal to the full copy\n",
              ok ? "PASS" : "FAIL", n_short, h.n, empty, h.k, m, top_k, wrong, worst, compared);
  return ok ? 0 : 1;
}

// Padding rows of a round hold whatever was there before. With both rankings a row of
// NaN comes out empty and its neighbours keep their words and scores.
int run_undefined(OnecatStream st, const Head& h) {
  constexpr int kRows = 3, kTop = 32;
  uint32_t seed = 5u;
  std::vector<half> x(size_t(kRows) * h.k);
  for (auto& v : x) v = __float2half(gauss(seed) * 1.3f);
  std::vector<int32_t> every(h.n);
  std::iota(every.begin(), every.end(), 0);
  size_t wb = 0;
  check_ok(onecat_lm_head_sm8_topk_workspace_bytes(kRows, h.n, h.k, &wb), "ws");
  DevBuf dx(x.size() * 2), ws(wb), ids(every.size() * 4), ov(kRows * kTop * 4), oi(kRows * kTop * 4);
  ids.put(every.data());
  auto* const vals = static_cast<float*>(ov.p);
  auto* const words = static_cast<int32_t*>(oi.p);
  OnecatLmHeadSm8TopkDesc full{};
  full.input = dx.p;
  full.scan_weight = h.scan_w;
  full.scan_scales = h.scan_s;
  for (int q = 0; q < h.planes; ++q) {
    full.weight[q] = h.w[q];
    full.scales[q] = h.s[q];
  }
  full.out_vals = vals;
  full.out_ids = words;
  full.workspace = ws.p;
  full.workspace_bytes = wb;
  full.m = kRows;
  full.n = h.n;
  full.k = h.k;
  full.top_k = kTop;
  const OnecatLmHeadScanTopkDesc list{dx.p, h.scan_w, h.scan_s, static_cast<const int32_t*>(ids.p),
                                      vals, words, ws.p, wb, kRows, h.n, h.k, kTop};
  std::vector<int32_t> id[2][2];
  std::vector<float> v[2][2];
  int wrong = 0;
  for (int undefined = 0; undefined < 2; ++undefined) {
    if (undefined) std::fill(&x[h.k], &x[h.k] + h.k, __float2half(NAN));
    dx.put(x.data());
    for (int kind = 0; kind < 2; ++kind) {
      check_ok(kind ? onecat_lm_head_scan_topk(&list, st) : onecat_lm_head_sm8_topk(&full, st), "rank");
      check_ok(onecat_stream_sync(st), "sync");
      id[kind][undefined].resize(kRows * kTop);
      v[kind][undefined].resize(kRows * kTop);
      check_cuda(cudaMemcpy(id[kind][undefined].data(), oi.p, oi.bytes, cudaMemcpyDeviceToHost), "i");
      check_cuda(cudaMemcpy(v[kind][undefined].data(), ov.p, ov.bytes, cudaMemcpyDeviceToHost), "v");
    }
  }
  for (int kind = 0; kind < 2; ++kind)
    for (int i = 0; i < kRows * kTop; ++i)
      wrong += i / kTop == 1 ? id[kind][1][i] != -1 || id[kind][0][i] < 0
                             : id[kind][1][i] != id[kind][0][i] || v[kind][1][i] != v[kind][0][i];
  std::printf("[%s] a row of NaN between two others: wrong=%d\n", wrong ? "FAIL" : "PASS", wrong);
  return wrong ? 1 : 0;
}

// Rows: random, many exact ties, mostly masked, all masked, NaN and +inf mixed in.
int run_select(OnecatStream st, int n, int k, float temp) {
  constexpr int kRows = 6;
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<half> x(size_t(kRows) * n);
  uint32_t seed = 5u + n;
  for (int i = 0; i < n; ++i) {
    x[i] = __float2half(gauss(seed) * 3.0f);
    x[size_t(n) + i] = __float2half(float(next(seed) % 9));
    x[size_t(2) * n + i] = __float2half(i % 997 == 5 ? gauss(seed) : -inf);
    x[size_t(3) * n + i] = __float2half(-inf);
    x[size_t(4) * n + i] = __float2half(next(seed) % 5 == 0 ? NAN : gauss(seed) - 20.0f);
    x[size_t(5) * n + i] = __float2half(-float(i % 4096) / 64.0f);
  }
  DevBuf dx(x.size() * 2), dt(kRows * 4), pk(size_t(kRows) * (2 * k + 2) * 4),
      av(kRows * 4), ai(kRows * 4);
  dx.put(x.data());
  std::vector<float> temps(kRows, temp);
  dt.put(temps.data());
  OnecatLocalTopkDesc d{};
  d.logits = dx.p;
  d.temperatures = static_cast<const float*>(dt.p);
  d.out_packed = static_cast<uint32_t*>(pk.p);
  d.num_rows = kRows;
  d.local_vocab_size = n;
  d.vocab_offset = 1000;
  d.k = k;
  check_ok(onecat_local_topk_fp16(&d, st), "local_topk");
  check_ok(onecat_local_argmax_fp16(dx.p, static_cast<float*>(av.p),
                                    static_cast<int32_t*>(ai.p), kRows, n, 1000, st),
           "local_argmax");
  check_ok(onecat_stream_sync(st), "sync");
  std::vector<uint32_t> got(size_t(kRows) * (2 * k + 2));
  std::vector<int32_t> arg(kRows);
  check_cuda(cudaMemcpy(got.data(), pk.p, pk.bytes, cudaMemcpyDeviceToHost), "packed");
  check_cuda(cudaMemcpy(arg.data(), ai.p, ai.bytes, cudaMemcpyDeviceToHost), "argmax");
  auto f = [](uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; };
  int wrong = 0;
  double lse_err = 0.0;
  for (int r = 0; r < kRows; ++r) {
    std::vector<int> order;
    for (int i = 0; i < n; ++i)
      if (__half2float(x[size_t(r) * n + i]) > -inf) order.push_back(i);
    auto val = [&](int i) { return __half2float(x[size_t(r) * n + i]); };
    const int have = std::min<int>(k, order.size());
    std::partial_sort(order.begin(), order.begin() + have, order.end(), [&](int a, int b) {
      return val(a) != val(b) ? val(a) > val(b) : a < b;
    });
    const uint32_t* const p = &got[size_t(r) * (2 * k + 2)];
    for (int i = 0; i < k; ++i)
      wrong += i < have ? (f(p[i]) != val(order[i]) || int(p[k + i]) != order[i] + 1000)
                        : (f(p[i]) != -inf || int(p[k + i]) != -1);
    if (have > 0) {
      double sum = 0.0;
      for (int i : order) sum += std::exp((double(val(i)) - val(order[0])) / temp);
      lse_err = std::max(lse_err, std::fabs(f(p[2 * k]) - (val(order[0]) / temp + std::log(sum))));
      wrong += arg[r] != order[0] + 1000;
    } else {
      wrong += f(p[2 * k]) != -inf;
    }
  }
  const bool ok = wrong == 0 && lse_err < 3e-5;
  std::printf("[%s] top-k of FP16 scores n=%-6d k=%-2d T=%.1f wrong=%d log-sum err %.1e\n",
              ok ? "PASS" : "FAIL", n, k, temp, wrong, lse_err);
  return ok ? 0 : 1;
}

void bench(OnecatSession sess, OnecatStream st) {
  const int n = 131072, k = 5632;
  const size_t q = size_t(n) * k;
  DevBuf w0(q), w1(q), s0(q / 64), s1(q / 64), sw(q / 2), ss(q / 64), x(size_t(64) * k * 2),
      ov(64 * 32 * 4), oi(64 * 32 * 4), lg(size_t(64) * n * 2), pk(64 * 130 * 4);
  std::vector<half> fill(size_t(64) * n);
  uint32_t seed = 3u;
  for (auto& v : fill) v = __float2half(gauss(seed) * 2.0f);
  lg.put(fill.data());
  x.put(fill.data());
  for (auto* b : {&w0, &w1, &sw}) check_cuda(cudaMemset(b->p, 0x15, b->bytes), "set");
  for (auto* b : {&s0, &s1, &ss}) check_cuda(cudaMemset(b->p, 0x15, b->bytes), "set");
  size_t wb = 0;
  check_ok(onecat_lm_head_sm8_topk_workspace_bytes(64, n, k, &wb), "ws");
  DevBuf ws(wb);
  auto time_us = [&](auto fn) {
    double best = 1e30;
    for (int t = 0; t < 4; ++t) {
      check_ok(onecat_stream_sync(st), "sync");
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 40; ++i) check_ok(fn(), "bench");
      check_ok(onecat_stream_sync(st), "sync");
      best = std::min(best, std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0).count() / 40);
    }
    return best * 1e6;
  };
  for (int m : {1, 4, 8, 16, 64}) {
    OnecatLmHeadSm8TopkDesc d{x.p, sw.p, ss.p, {w0.p, w1.p}, {s0.p, s1.p},
                              static_cast<float*>(ov.p), static_cast<int32_t*>(oi.p),
                              ws.p, wb, m, n, k, 1, 0, 0};
    OnecatGemmSm8MultiDesc g{};
    g.m = m;
    g.num_segments = 1;
    g.num_parts = 2;
    g.parts[0] = {x.p, w0.p, s0.p, 0, k, 0};
    g.parts[1] = {x.p, w1.p, s1.p, 0, k, 0};
    g.segments[0] = {lg.p, 0, n, 0, 2, 0, ONECAT_DTYPE_FP16, 0};
    OnecatLocalTopkDesc t{};
    t.logits = lg.p;
    t.out_packed = static_cast<uint32_t*>(pk.p);
    t.num_rows = m;
    t.local_vocab_size = n;
    t.k = 64;
    const double head = time_us([&] { return onecat_lm_head_sm8_topk(&d, st); });
    const double arg = time_us([&] {
      return onecat_local_argmax_fp16(lg.p, static_cast<float*>(ov.p),
                                      static_cast<int32_t*>(oi.p), m, n, 0, st);
    });
    const double top = time_us([&] { return onecat_local_topk_fp16(&t, st); });
    const double full = time_us([&] { return onecat_gemm_sm8_multi(sess, &g, st); });
    std::printf("m=%-3d head top-1 %6.1f us | full pass %6.1f | argmax %5.1f | top-64 with "
                "log-sum %5.1f\n", m, head, full, arg, top);
  }
}

void bench_short(OnecatStream st) {
  constexpr int kMaxTiles = 960, k = 5632;
  const size_t rows = size_t(kMaxTiles) * 64;
  DevBuf sw(rows * k / 2), ss(rows * k / 64), x(size_t(8) * k * 2), ids(rows * 4), ov(8 * 32 * 4),
      oi(8 * 32 * 4);
  for (auto* b : {&sw, &ss, &x, &ids}) check_cuda(cudaMemset(b->p, 0x15, b->bytes), "set");
  size_t wb = 0;
  check_ok(onecat_lm_head_sm8_topk_workspace_bytes(8, int(rows), k, &wb), "ws");
  DevBuf ws(wb);
  for (int m : {1, 2, 4})
    for (int tiles = 192; tiles <= kMaxTiles; tiles += tiles < 640 ? 32 : 64) {
      const OnecatLmHeadScanTopkDesc d{x.p, sw.p, ss.p, static_cast<const int32_t*>(ids.p),
                                       static_cast<float*>(ov.p), static_cast<int32_t*>(oi.p),
                                       ws.p, wb, m, tiles * 64, k, 32};
      double best = 1e30;
      for (int t = 0; t < 4; ++t) {
        check_ok(onecat_stream_sync(st), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 40; ++i) check_ok(onecat_lm_head_scan_topk(&d, st), "scan_topk");
        check_ok(onecat_stream_sync(st), "sync");
        best = std::min(best, std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - t0).count() / 40);
      }
      std::printf("m=%d %4d tiles = %6d words per card: %6.1f us, %5.0f GB/s\n", m, tiles,
                  tiles * 64, best * 1e6, double(tiles) * 64 * k * (0.5 + 1.0 / 64) / best * 1e-9);
    }
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess;
  OnecatStream st;
  check_ok(onecat_session_create(0, &sess), "session");
  check_ok(onecat_stream_create(sess, 0, &st), "stream");
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    bench(sess, st);
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "short") == 0) {
    bench_short(st);
    return 0;
  }
  int bad = 0;
  {
    const Head h(st, 8192, 1408, 2, 11u);
    for (int m : {1, 3, 8, 9, 40, 70}) bad += run_head(st, h, m, m == 3 ? 32 : 1, 0, 0);
    for (int m : {1, 4, 9}) bad += run_short(st, h, 2048 + 64 * m, 100 * m, m, m == 4 ? 1 : 32);
    bad += run_head(st, h, 4, 32, 8192 - 77, 131072);
    bad += run_undefined(st, h);
  }
  {
    const Head h(st, 4096, 5632, 1, 23u);
    bad += run_head(st, h, 4, 1, 0, 0) + run_head(st, h, 5, 32, 3000, 7);
    bad += run_short(st, h, 2048, 0, 2, 32) + run_short(st, h, 2048, 2030, 3, 32);
  }
  {
    const Head h(st, 2048, 128, 2, 31u);  // smallest shape: every tile is a candidate
    bad += run_head(st, h, 2, 32, 0, 0);
  }
  for (int n : {2112, 64640}) {  // tile counts that are not multiples of eight
    const Head h(st, n, 256, 2, 41u);
    bad += run_head(st, h, 5, 1, 0, 0) + run_head(st, h, 12, 32, n - 40, 0);
  }
  bad += run_select(st, 131072, 64, 1.0f);
  bad += run_select(st, 124160, 64, 0.7f);
  bad += run_select(st, 262272, 32, 1.0f);
  bad += run_select(st, 50001, 64, 1.3f);  // rows are not 16-byte aligned
  bad += run_select(st, 640, 64, 1.0f);
  std::printf("%s test_lm_head_sm8_topk\n", bad ? "[FAIL]" : "[PASS]");
  return bad ? 1 : 0;
}
