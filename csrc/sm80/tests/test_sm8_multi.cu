// SPDX-License-Identifier: Apache-2.0
// Parity, repeatability and padding-safety test for onecat_gemm_sm8_multi against
// an FP64 CPU reference. `test_sm8_multi bench` also prints GB/s on layer shapes.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"
#include "sm8_test_util.cuh"

namespace {

using namespace sm8_test;

struct PartSpec { int k; int input; int64_t pad; };
struct SegSpec { int n; int act; bool fp32; int64_t pad; std::vector<PartSpec> parts; };

float act_ref(double y, float limit) {
  const float xf = __half2float(__float2half(float(y)));
  if (!(xf > 0.0f)) return 0.0f;
  const float c = limit > 0.0f ? limit * std::tanh(xf / limit) : xf;
  const float r = __half2float(__float2half(c));
  return r * r;
}

int run_case(OnecatSession sess, OnecatStream stream, const char* name, int m,
             const std::vector<SegSpec>& segs, float limit) {
  OnecatGemmSm8MultiDesc d{};
  d.m = m;
  d.clamp_limit = limit;
  std::vector<std::unique_ptr<DevBuf>> own;
  std::vector<Plane> planes;
  std::vector<std::vector<half>> inputs;
  std::vector<std::pair<int, int64_t>> in_shape;
  uint32_t seed = 77u + m;
  // Inputs are shared by index, so segments can reuse one tensor.
  for (const auto& s : segs)
    for (const auto& q : s.parts)
      while (int(in_shape.size()) <= q.input) in_shape.push_back({0, 0});
  for (const auto& s : segs)
    for (const auto& q : s.parts) in_shape[q.input] = {q.k, q.k + q.pad};
  std::vector<void*> in_dev;
  for (auto& [k, ld] : in_shape) {
    std::vector<half> x(size_t(m) * ld);
    for (auto& v : x) v = __float2half(gauss(seed) * 0.8f);
    own.push_back(std::make_unique<DevBuf>(x.size() * 2));
    own.back()->put(x.data());
    in_dev.push_back(own.back()->p);
    inputs.push_back(std::move(x));
  }
  std::vector<DevBuf*> outs;
  for (size_t i = 0; i < segs.size(); ++i) {
    const auto& s = segs[i];
    OnecatSm8Segment& o = d.segments[d.num_segments++];
    o.n = s.n;
    o.first_part = d.num_parts;
    o.num_parts = int(s.parts.size());
    o.act = s.act;
    o.out_dtype = s.fp32 ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16;
    o.output_stride = s.pad ? s.n + s.pad : 0;
    own.push_back(std::make_unique<DevBuf>(size_t(m) * (s.n + s.pad) * (s.fp32 ? 4 : 2)));
    outs.push_back(own.back().get());
    o.output = own.back()->p;
    for (const auto& q : s.parts) {
      planes.push_back(make_plane(s.n, q.k, 0.03f, ++seed));
      const Plane& pl = planes.back();
      own.push_back(std::make_unique<DevBuf>(pl.q.size()));
      own.back()->put(pl.q.data());
      void* w = own.back()->p;
      own.push_back(std::make_unique<DevBuf>(pl.s.size() * 2));
      own.back()->put(pl.s.data());
      OnecatSm8Part& part = d.parts[d.num_parts++];
      part = {in_dev[q.input], w, own.back()->p, q.pad ? q.k + q.pad : 0, q.k, 0};
    }
  }
  std::vector<std::vector<uint8_t>> first;
  int bad = 0;
  double worst = 0.0;
  for (int rep = 0; rep < 4; ++rep) {
    for (auto* b : outs) check_cuda(cudaMemset(b->p, 0x7B, b->bytes), "memset");
    check_ok(onecat_gemm_sm8_multi(sess, &d, stream), name);
    check_ok(onecat_stream_sync(stream), "sync");
    for (size_t i = 0; i < segs.size(); ++i) {
      std::vector<uint8_t> h(outs[i]->bytes);
      check_cuda(cudaMemcpy(h.data(), outs[i]->p, h.size(), cudaMemcpyDeviceToHost), "get");
      if (rep == 0) {
        first.push_back(std::move(h));
      } else if (h != first[i]) {
        std::fprintf(stderr, "[FAIL] %s seg %zu: run %d differs from run 0\n", name, i, rep);
        ++bad;
      }
    }
  }
  size_t pi = 0;
  for (size_t i = 0; i < segs.size(); ++i) {
    const auto& s = segs[i];
    const int64_t ldo = s.n + s.pad;
    std::vector<double> ref(size_t(m) * s.n, 0.0);
    std::vector<std::thread> pool;
    const size_t p0 = pi;
    pi += s.parts.size();
    for (int w = 0; w < 24; ++w)
      pool.emplace_back([&, w] {
        for (int64_t e = w; e < int64_t(m) * s.n; e += 24) {
          const int row = int(e / s.n), col = int(e % s.n);
          double acc = 0.0;
          for (size_t q = 0; q < s.parts.size(); ++q) {
            const auto& sp = s.parts[q];
            const half* x = inputs[sp.input].data() + size_t(row) * (sp.k + sp.pad);
            const float* v = planes[p0 + q].value.data() + size_t(col) * sp.k;
            for (int c = 0; c < sp.k; ++c) acc += double(__half2float(x[c])) * v[c];
          }
          ref[e] = acc;
        }
      });
    for (auto& th : pool) th.join();
    double num = 0.0, den = 0.0, mx = 0.0;
    for (int row = 0; row < m; ++row)
      for (int64_t c = 0; c < ldo; ++c) {
        const size_t at = size_t(row) * ldo + c;
        if (c >= s.n) {
          const size_t es = s.fp32 ? 4 : 2;
          for (size_t b = 0; b < es; ++b)
            if (first[i][at * es + b] != 0x7B) ++bad;  // wrote outside [0, n)
          continue;
        }
        const double y = ref[size_t(row) * s.n + c];
        const double want = s.act ? act_ref(y, limit) : y;
        const double got = s.fp32 ? reinterpret_cast<const float*>(first[i].data())[at]
                                  : __half2float(reinterpret_cast<const half*>(first[i].data())[at]);
        num += (got - want) * (got - want);
        den += want * want;
        mx = std::max(mx, std::fabs(got - want));
      }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    worst = std::max(worst, rel);
    const double tol = m > 256 ? 6e-4 : (s.fp32 ? 5e-6 : (s.act ? 1.5e-3 : 5e-4));
    if (!(rel <= tol)) {
      std::fprintf(stderr, "[FAIL] %s seg %zu: rel err %.3e > %.1e (max abs %.3e)\n", name, i, rel, tol, mx);
      ++bad;
    }
  }
  std::printf("[%s] %-18s m=%-4d worst rel err %.2e\n", bad ? "FAIL" : "PASS", name, m, worst);
  return bad;
}

using Segs = std::vector<SegSpec>;
const Segs kGdpIn = {{2560, 0, false, 13076, {{5632, 0, 0}}}, {7680, 0, false, 0, {{5632, 0, 0}}},
                     {3840, 0, false, 0, {{5632, 0, 0}}}, {1280, 0, false, 0, {{5632, 0, 0}}},
                     {20, 0, false, 4, {{5632, 0, 0}, {5632, 0, 0}}},
                     {60, 0, false, 7, {{5632, 0, 0}, {5632, 0, 0}}}};
const Segs kGdpOut = {{5632, 0, false, 0, {{1280, 0, 0}}}};
const Segs kMoeIn = {{1536, 0, false, 0, {{5632, 0, 0}}}, {512, 0, true, 0, {{5632, 0, 0}, {5632, 0, 0}}},
                     {3584, 1, false, 0, {{5632, 1, 0}}}};
const Segs kMoeOut = {{5632, 0, false, 0, {{3584, 0, 0}, {768, 1, 768}}}};

// Cycles through enough weight copies that every launch reads HBM, not L2.
void bench(OnecatSession sess, OnecatStream stream, const char* name, const Segs& segs, int m) {
  size_t bytes = 0;
  int parts = 0;
  for (const auto& s : segs)
    for (const auto& q : s.parts) {
      bytes += size_t((s.n + 63) / 64 * 64) * q.k / 64 * 65;
      ++parts;
    }
  const size_t copies = size_t(300) * 1000 * 1000 / bytes + 1;
  DevBuf pool((bytes + size_t(512) * parts) * copies), x(size_t(m) * 12288 * 2), y(size_t(m) * 65536 * 4);
  check_cuda(cudaMemset(pool.p, 0x15, pool.bytes), "memset");
  check_cuda(cudaMemset(x.p, 0x2C, x.bytes), "memset");
  char* at = static_cast<char*>(pool.p);
  auto take = [&](size_t n) { char* r = at; at += (n + 255) / 256 * 256; return r; };
  std::vector<OnecatGemmSm8MultiDesc> desc(copies);
  for (auto& d : desc) {
    d = OnecatGemmSm8MultiDesc{};
    d.m = m;
    d.clamp_limit = 16.0f;
    for (const auto& s : segs) {
      d.segments[d.num_segments++] = {y.p, 0, s.n, d.num_parts, int(s.parts.size()), s.act,
                                      s.fp32 ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16, 0};
      for (const auto& q : s.parts) {
        const size_t np = (s.n + 63) / 64 * 64;
        char* w = take(np * q.k);
        char* sc = take(np * (q.k / 128) * 2);
        d.parts[d.num_parts++] = {x.p, w, sc, 0, q.k, 0};
      }
    }
  }
  size_t turn = 0;
  const int reps = m > 16 ? 20 : 200;
  double best = 1e30;
  for (int t = 0; t < 5; ++t) {
    check_ok(onecat_stream_sync(stream), "sync");
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) check_ok(onecat_gemm_sm8_multi(sess, &desc[turn++ % copies], stream), name);
    check_ok(onecat_stream_sync(stream), "sync");
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps);
  }
  const double macs = double(bytes) / 65 * 64 * m;
  std::printf("[BENCH] %-8s m=%-4d %7.1f us  %6.0f GB/s  %6.1f TMAC/s\n", name, m, best * 1e6,
              bytes / best / 1e9, macs / best / 1e12);
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  check_ok(onecat_session_create(0, &sess), "session_create");
  check_ok(onecat_stream_create(sess, 0, &stream), "stream_create");
  const Segs head = {{65536, 0, true, 0, {{5632, 0, 0}}}};
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    for (int m : {1, 4, 16, 64, 256, 2048}) {
      bench(sess, stream, "gdp_in", kGdpIn, m);
      bench(sess, stream, "gdp_out", kGdpOut, m);
      bench(sess, stream, "moe_in", kMoeIn, m);
      bench(sess, stream, "moe_out", kMoeOut, m);
      if (m <= 8) bench(sess, stream, "lm_head", head, m);
    }
    return 0;
  }
  int bad = 0;
  for (int m : {1, 4, 7, 11, 16, 29, 64, 300}) {
    bad += run_case(sess, stream, "moe_out", m, kMoeOut, 0.0f);
    bad += run_case(sess, stream, "moe_in", m, kMoeIn, 16.0f);
  }
  for (int m : {1, 3, 8, 13}) {  // few blocks: twice the warps
    bad += run_case(sess, stream, "shared_w1", m, {{3584, 1, false, 0, {{5632, 0, 0}}}}, 16.0f);
    bad += run_case(sess, stream, "moe_gate", m,
                    {{1536, 0, false, 0, {{5632, 0, 0}}}, {512, 0, true, 0, {{5632, 0, 0}, {5632, 0, 0}}}}, 0.0f);
  }
  for (int m : {1, 4, 9, 270}) {
    bad += run_case(sess, stream, "gdp_in", m, kGdpIn, 0.0f);
    bad += run_case(sess, stream, "gdp_out", m, kGdpOut, 0.0f);
    bad += run_case(sess, stream, "small_k", m,
                    {{65, 1, true, 3, {{128, 0, 8}}}, {8, 0, true, 0, {{128, 0, 8}, {256, 1, 0}}}}, 0.0f);
  }
  OnecatGemmSm8MultiDesc d{};
  d.m = 1;
  if (onecat_gemm_sm8_multi(sess, &d, stream) != ONECAT_ERR_INVALID_ARG) ++bad;
  std::printf(bad ? "[FAIL] test_sm8_multi: %d problems\n" : "[PASS] test_sm8_multi\n", bad);
  return bad ? 1 : 0;
}
