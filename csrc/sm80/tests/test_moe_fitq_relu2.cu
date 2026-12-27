// SPDX-License-Identifier: Apache-2.0
// Parity and repeatability test for onecat_moe_fitq_relu2_forward against a CPU
// reference written from the FITQ 1.0 format text (ring windows, SyAv words,
// row-major tiles). Expert widths vary, including odd multiples of 64 and 0.
// `test_moe_fitq_relu2 bench` prints GB/s on a 512-expert layer.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"

namespace {

constexpr int D = 1536;
constexpr int TOPK = 10;
constexpr double kCentre = 32347.0 / 256.0;
constexpr float kLimit = 16.0f;

void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA FAIL %s: %s\n", msg, cudaGetErrorString(err));
    std::exit(1);
  }
}

void check_ok(OnecatStatus st, const char* msg) {
  if (st != ONECAT_OK) {
    std::fprintf(stderr, "ONECAT FAIL %s: st=%d (%s)\n", msg, static_cast<int>(st), onecat_last_error());
    std::exit(1);
  }
}

uint32_t next(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float gauss(uint32_t& s) {
  float t = 0.0f;
  for (int i = 0; i < 6; ++i) t += static_cast<float>(next(s)) / 4294967296.0f;
  return (t - 3.0f) * 1.4142f;
}

void parallel(int n, const std::function<void(int)>& f) {
  std::vector<std::thread> pool;
  const int w = std::min(n, 48);
  for (int t = 0; t < w; ++t)
    pool.emplace_back([&, t] { for (int i = t; i < n; i += w) f(i); });
  for (auto& th : pool) th.join();
}

struct DevBuf {
  void* p = nullptr;
  size_t bytes = 0;
  explicit DevBuf(size_t n) : bytes(n) { check_cuda(cudaMalloc(&p, std::max<size_t>(n, 16)), "malloc"); }
  DevBuf(const DevBuf&) = delete;
  ~DevBuf() { cudaFree(p); }
  // The copy may return before the data is there, and streams of the library do not wait for it.
  void put(const void* h) {
    check_cuda(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice), "put");
    check_cuda(cudaDeviceSynchronize(), "put sync");
  }
  void get(void* h, size_t n) { check_cuda(cudaMemcpy(h, p, n, cudaMemcpyDeviceToHost), "get"); }
};

// One t3 tile: 24 big-endian-bit words -> 16 x 16 values, row major.
void decode_tile(const uint32_t* w, uint8_t* out, size_t stride) {
  static const uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
  for (int t = 0; t < 64; ++t) {
    const int start = ((t + 1) * 12 - 32 + 768) % 768;
    uint32_t state = 0;
    for (int b = 0; b < 32; ++b) {
      const int at = (start + b) % 768;
      state = (state << 1) | ((w[at / 32] >> (31 - at % 32)) & 1u);
    }
    const uint32_t r1 = state * K[t & 3];
    const uint32_t r = (r1 & 0x87878787u) * 0x11u + r1;
    for (int v = 0; v < 4; ++v) out[size_t(t / 4) * stride + (t % 4) * 4 + v] = uint8_t(r >> (8 * v));
  }
}

struct Expert {
  int inter;
  std::vector<uint8_t> q1, q2;           // [I, D], [D, I]
  std::vector<double> s1, s2, in2;       // signed row scales, second input signs
};

struct Layer {
  std::vector<Expert> experts;
  std::vector<OnecatFitqRelu2Expert> records;
  std::vector<uint8_t> pool;
  std::vector<uint32_t> in_signs;
  int max_inter = 0;
};

Layer make_layer(const std::vector<int>& widths, float unit) {
  Layer L;
  uint32_t rng = 0x51CA7u;
  const auto take = [&](size_t bytes) {
    const size_t at = (L.pool.size() + 255) / 256 * 256;
    L.pool.resize(at + bytes);
    return at;
  };
  L.in_signs.resize(D / 32);
  for (auto& v : L.in_signs) v = next(rng) * 2654435761u;
  for (int I : widths) {
    OnecatFitqRelu2Expert r{};
    r.inter = I;
    r.w1_unit = r.w2_unit = unit;
    const size_t wb = size_t(I / 16) * (D / 16) * 96;
    r.w1_off = int64_t(take(wb));
    r.w2_off = int64_t(take(wb));
    r.w1_svh_off = int64_t(take(size_t(I) * 2));
    r.w2_svh_off = int64_t(take(size_t(D) * 2));
    r.w2_isign_off = int64_t(take(size_t(I) / 8));
    L.records.push_back(r);
    L.max_inter = std::max(L.max_inter, I);
  }
  L.pool.resize((L.pool.size() + 255) / 256 * 256);
  L.experts.resize(widths.size());
  parallel(int(widths.size()), [&](int e) {
    uint32_t s = 7919u * (e + 1);
    const int I = widths[e];
    const OnecatFitqRelu2Expert& r = L.records[e];
    Expert& x = L.experts[e];
    x.inter = I;
    auto* w1 = reinterpret_cast<uint32_t*>(L.pool.data() + r.w1_off);
    auto* w2 = reinterpret_cast<uint32_t*>(L.pool.data() + r.w2_off);
    const size_t words = size_t(I / 16) * (D / 16) * 24;
    for (size_t i = 0; i < words; ++i) { w1[i] = next(s) * 2654435761u; w2[i] = next(s) * 2654435761u; }
    x.q1.resize(size_t(I) * D);
    x.q2.resize(size_t(I) * D);
    for (int n = 0; n < I / 16; ++n)
      for (int k = 0; k < D / 16; ++k)
        decode_tile(w1 + (size_t(n) * (D / 16) + k) * 24, x.q1.data() + size_t(n) * 16 * D + k * 16, D);
    for (int n = 0; n < D / 16; ++n)
      for (int k = 0; k < I / 16; ++k)
        decode_tile(w2 + (size_t(n) * (I / 16) + k) * 24, x.q2.data() + size_t(n) * 16 * I + k * 16, I);
    const auto scales = [&](int64_t off, int n, float amp, std::vector<double>& out) {
      auto* h = reinterpret_cast<half*>(L.pool.data() + off);
      for (int i = 0; i < n; ++i) {
        const float m = amp * (0.5f + (next(s) & 1023) / 1024.0f);
        h[i] = __float2half((next(s) & 1) ? -m : m);
        out.push_back(__half2float(h[i]));
      }
    };
    scales(r.w1_svh_off, I, 0.06f, x.s1);
    scales(r.w2_svh_off, D, 0.05f, x.s2);
    auto* sb = reinterpret_cast<uint32_t*>(L.pool.data() + r.w2_isign_off);
    for (int i = 0; i < I / 32; ++i) sb[i] = next(s) * 2654435761u;
    for (int i = 0; i < I; ++i) x.in2.push_back((sb[i / 32] >> (i % 32)) & 1u ? -1.0 : 1.0);
  });
  return L;
}

void hadamard(double* v, int n, int b) {
  for (int at = 0; at < n; at += b) {
    for (int d = 1; d < b; d <<= 1)
      for (int i = 0; i < b; ++i)
        if (!(i & d)) {
          const double p = v[at + i], q = v[at + i + d];
          v[at + i] = p + q;
          v[at + i + d] = p - q;
        }
    for (int i = 0; i < b; ++i) v[at + i] /= std::sqrt(double(b));
  }
}

void quantize64(std::vector<double>& v) {
  for (size_t at = 0; at < v.size(); at += 64) {
    float peak = 0.0f;
    for (int i = 0; i < 64; ++i) peak = std::max(peak, float(std::fabs(v[at + i])));
    const float qs = peak > 0.0f ? 127.0f / peak : 0.0f;
    for (int i = 0; i < 64; ++i) v[at + i] = std::nearbyint(float(v[at + i]) * qs) * (double(peak) / 127.0);
  }
}

// `a8` reproduces the kernel's INT8 activations; without it the math is exact.
std::vector<double> reference(const Layer& L, const float* x, int e, bool a8) {
  const Expert& E = L.experts[e];
  const double unit = L.records[e].w1_unit;
  std::vector<double> u(D), y(E.inter), out(D, 0.0);
  for (int k = 0; k < D; ++k) u[k] = (L.in_signs[k / 32] >> (k % 32)) & 1u ? -double(x[k]) : double(x[k]);
  hadamard(u.data(), D, 128);
  if (a8) quantize64(u);
  for (int i = 0; i < E.inter; ++i) {
    double s = 0.0;
    const uint8_t* q = E.q1.data() + size_t(i) * D;
    for (int k = 0; k < D; ++k) s += (q[k] - kCentre) * u[k];
    y[i] = s * unit * std::fabs(E.s1[i]);
  }
  hadamard(y.data(), E.inter, 64);
  for (int i = 0; i < E.inter; ++i) {
    const double v = std::max(kLimit * std::tanh((E.s1[i] < 0 ? -y[i] : y[i]) / kLimit), 0.0);
    y[i] = v * v * E.in2[i];
  }
  hadamard(y.data(), E.inter, 64);
  if (a8) quantize64(y);
  for (int n = 0; n < D; ++n) {
    double s = 0.0;
    const uint8_t* q = E.q2.data() + size_t(n) * E.inter;
    for (int i = 0; i < E.inter; ++i) s += (q[i] - kCentre) * y[i];
    out[n] = s * unit * std::fabs(E.s2[n]);
  }
  hadamard(out.data(), D, 128);
  for (int n = 0; n < D; ++n) if (E.s2[n] < 0) out[n] = -out[n];
  return out;
}

double rel_err(const std::vector<double>& got, const std::vector<double>& want) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    num += (got[i] - want[i]) * (got[i] - want[i]);
    den += want[i] * want[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

int run_case(OnecatSession sess, OnecatStream stream, const Layer& L, DevBuf& pool, DevBuf& recs,
             DevBuf& signs, int M, bool defer, OnecatDtype in, OnecatDtype out_type) {
  const int E = int(L.records.size());
  uint32_t rng = 4242u + M;
  std::vector<float> xf(size_t(M) * D);
  std::vector<uint16_t> xb(xf.size());
  for (size_t i = 0; i < xf.size(); ++i) {
    const float g = gauss(rng) * 0.8f;
    if (in == ONECAT_DTYPE_FP16) {
      const half h = __float2half(g);
      xf[i] = __half2float(h);
      std::memcpy(&xb[i], &h, 2);
    } else {
      uint32_t u;
      std::memcpy(&u, &g, 4);
      xb[i] = uint16_t(u >> 16);
      u &= 0xFFFF0000u;
      std::memcpy(&xf[i], &u, 4);
    }
  }
  std::vector<int32_t> ids(size_t(M) * TOPK);
  std::vector<float> wts(ids.size());
  for (int m = 0; m < M; ++m) {
    std::vector<int> perm(E);
    for (int e = 0; e < E; ++e) perm[e] = e;
    for (int k = 0; k < TOPK; ++k) {
      std::swap(perm[k], perm[k + next(rng) % (E - k)]);
      ids[size_t(m) * TOPK + k] = perm[k];
      wts[size_t(m) * TOPK + k] = 0.05f + (next(rng) & 255) / 400.0f;
    }
  }
  DevBuf dx(xb.size() * 2), di(ids.size() * 4), dw(wts.size() * 4);
  dx.put(xb.data());
  di.put(ids.data());
  dw.put(wts.data());
  const bool f32 = defer || out_type == ONECAT_DTYPE_FP32;
  const size_t out_n = size_t(M) * (defer ? TOPK : 1) * D;
  DevBuf dout(out_n * (f32 ? 4 : 2));
  size_t ws_bytes = 0;
  check_ok(onecat_moe_fitq_relu2_workspace_bytes(M, D, L.max_inter, TOPK, E, &ws_bytes), "ws");
  DevBuf ws(ws_bytes);
  OnecatMoeFitqRelu2Desc d{};
  d.hidden_states = dx.p;
  d.expert_ids = static_cast<const int32_t*>(di.p);
  d.expert_weights = static_cast<const float*>(dw.p);
  d.pool = pool.p;
  d.experts = static_cast<const OnecatFitqRelu2Expert*>(recs.p);
  d.w1_in_signs = static_cast<const uint32_t*>(signs.p);
  d.output = dout.p;
  d.workspace = ws.p;
  d.workspace_bytes = ws_bytes;
  d.num_tokens = M;
  d.num_experts = E;
  d.top_k = TOPK;
  d.hidden_size = D;
  d.max_inter = L.max_inter;
  d.w1_code = d.w2_code = 2;
  d.clamp_limit = kLimit;
  d.input_dtype = in;
  d.output_dtype = out_type;
  d.defer_route_sum = defer;
  int bad = 0;
  std::vector<uint8_t> first, again(dout.bytes);
  for (int rep = 0; rep < 4; ++rep) {
    check_cuda(cudaMemset(dout.p, 0x7F, dout.bytes), "memset");
    check_cuda(cudaMemset(ws.p, 0xFF, ws.bytes), "memset");
    check_ok(onecat_moe_fitq_relu2_forward(sess, &d, stream), "forward");
    check_ok(onecat_stream_sync(stream), "sync");
    dout.get(again.data(), again.size());
    if (rep == 0) first = again;
    else if (first != again) { std::fprintf(stderr, "[FAIL] M=%d run %d differs\n", M, rep); ++bad; }
  }
  // Large batches: check a sample of tokens, every one of them for small M.
  std::vector<int> toks;
  for (int m = 0; m < M; m += std::max(1, M / 40)) toks.push_back(m);
  std::vector<double> got, exact(toks.size() * (defer ? TOPK : 1) * D, 0.0), a8 = exact;
  for (int m : toks)
    for (size_t i = 0; i < size_t(defer ? TOPK : 1) * D; ++i) {
      const size_t at = size_t(m) * (defer ? TOPK : 1) * D + i;
      if (f32) { got.push_back(reinterpret_cast<const float*>(first.data())[at]); continue; }
      const uint16_t h = reinterpret_cast<const uint16_t*>(first.data())[at];
      if (out_type == ONECAT_DTYPE_FP16) { half v; std::memcpy(&v, &h, 2); got.push_back(__half2float(v)); }
      else { const uint32_t u = uint32_t(h) << 16; float v; std::memcpy(&v, &u, 4); got.push_back(v); }
    }
  parallel(int(toks.size()), [&](int ti) {
    const int m = toks[ti];
    for (int k = 0; k < TOPK; ++k) {
      const size_t a = size_t(m) * TOPK + k;
      const auto r0 = reference(L, xf.data() + size_t(m) * D, ids[a], false);
      const auto r1 = reference(L, xf.data() + size_t(m) * D, ids[a], true);
      for (int n = 0; n < D; ++n) {
        const size_t at = defer ? (size_t(ti) * TOPK + k) * D + n : size_t(ti) * D + n;
        exact[at] += r0[n] * (defer ? 1.0 : wts[a]);
        a8[at] += r1[n] * (defer ? 1.0 : wts[a]);
      }
    }
  });
  const double e_a8 = rel_err(got, a8), e_exact = rel_err(got, exact);
  // Prefill tiles rotate in FP16, which flips INT8 values that sit on a rounding
  // edge; the distance to exact math must not move.
  const double tol = M > 128 || out_type == ONECAT_DTYPE_BF16 ? 3e-3 : (f32 ? 2e-4 : 6e-4);
  if (!(e_a8 <= tol) || !(e_exact <= 1e-2)) ++bad;
  std::printf("[%s] M=%-5d defer=%d in=%d out=%d  vs INT8 math %.2e  vs exact math %.2e  ws %.1f MiB\n",
              bad ? "FAIL" : "PASS", M, defer, int(in), int(out_type), e_a8, e_exact, ws_bytes / 1048576.0);
  return bad;
}

void bench(OnecatSession sess, OnecatStream stream, int inter) {
  const int E = 512;
  const size_t wb = size_t(inter / 16) * (D / 16) * 96;
  const size_t svh1 = size_t(inter) * 2, sg = (size_t(inter) / 8 + 255) / 256 * 256;
  const size_t per = 2 * wb + (svh1 + 255) / 256 * 256 + D * 2 + sg;
  DevBuf pool(per * E), recs(size_t(E) * 64), signs(D / 8);
  check_cuda(cudaMemset(pool.p, 0x2A, pool.bytes), "memset");
  check_cuda(cudaMemset(signs.p, 0x5A, signs.bytes), "memset");
  std::vector<OnecatFitqRelu2Expert> r(E);
  for (int e = 0; e < E; ++e) {
    const int64_t at = int64_t(per) * e;
    r[e] = {at, at + int64_t(wb), at + int64_t(2 * wb), at + int64_t(2 * wb + (svh1 + 255) / 256 * 256),
            at + int64_t(per - sg), inter, 0.02f, 0.02f, {0, 0, 0}};
  }
  recs.put(r.data());
  uint32_t rng = 99u;
  for (int M : {1, 4, 8, 64, 512, 2048}) {
    std::vector<int32_t> ids(size_t(M) * TOPK);
    std::vector<float> w(ids.size(), 0.1f);
    std::vector<char> seen(E, 0);
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < TOPK; ++k) {
        int e;
        bool dup;
        do {
          e = int(next(rng) % E);
          dup = false;
          for (int q = 0; q < k; ++q) dup |= ids[size_t(m) * TOPK + q] == e;
        } while (dup);
        ids[size_t(m) * TOPK + k] = e;
        seen[e] = 1;
      }
    const double bytes = double(std::count(seen.begin(), seen.end(), 1)) * 2 * wb;
    size_t wsb = 0;
    check_ok(onecat_moe_fitq_relu2_workspace_bytes(M, D, inter, TOPK, E, &wsb), "ws");
    const bool defer = M <= 64;
    DevBuf ws(wsb), x(size_t(M) * D * 2), di(ids.size() * 4), dw(w.size() * 4), out(size_t(M) * (defer ? TOPK * 4 : 2) * D);
    check_cuda(cudaMemset(x.p, 0x2C, x.bytes), "memset");
    di.put(ids.data());
    dw.put(w.data());
    OnecatMoeFitqRelu2Desc d{x.p, static_cast<int32_t*>(di.p), static_cast<float*>(dw.p), pool.p,
                             static_cast<OnecatFitqRelu2Expert*>(recs.p), static_cast<uint32_t*>(signs.p), out.p,
                             ws.p, wsb, M, E, TOPK, D, inter, 2, 2, kLimit, ONECAT_DTYPE_FP16, ONECAT_DTYPE_FP16, defer};
    const int reps = M >= 64 ? 10 : 200;
    double best = 1e30;
    for (int t = 0; t < 5; ++t) {
      check_ok(onecat_stream_sync(stream), "sync");
      const auto t0 = std::chrono::steady_clock::now();
      for (int q = 0; q < reps; ++q) check_ok(onecat_moe_fitq_relu2_forward(sess, &d, stream), "bench");
      check_ok(onecat_stream_sync(stream), "sync");
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps);
    }
    std::printf("[BENCH] I=%d M=%-5d %8.1f us  %6.0f GB/s  %6.1f TMAC/s  ws %.0f MiB\n", inter, M, best * 1e6,
                bytes / best / 1e9, double(M) * TOPK * 2 * inter * D / best / 1e12, wsb / 1048576.0);
  }
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  check_ok(onecat_session_create(0, &sess), "session_create");
  check_ok(onecat_stream_create(sess, 0, &stream), "stream_create");
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    bench(sess, stream, 3584);
    if (argc > 2) bench(sess, stream, std::atoi(argv[2]));
    return 0;
  }
  const Layer L = make_layer({3584, 832, 64, 192, 1728, 2048, 0, 128, 3520, 960, 1024, 448, 2624, 64, 320, 1280}, 0.0209f);
  DevBuf pool(L.pool.size()), recs(L.records.size() * 64), signs(L.in_signs.size() * 4);
  pool.put(L.pool.data());
  recs.put(L.records.data());
  signs.put(L.in_signs.data());
  int bad = 0;
  const auto run = [&](int M, bool defer, OnecatDtype in, OnecatDtype out) {
    bad += run_case(sess, stream, L, pool, recs, signs, M, defer, in, out);
  };
  const OnecatDtype F16 = ONECAT_DTYPE_FP16, B16 = ONECAT_DTYPE_BF16, F32 = ONECAT_DTYPE_FP32;
  for (int M : {1, 4, 8, 33}) run(M, true, F16, F16);
  run(4, false, F16, F32);
  run(4, false, B16, F16);
  run(100, false, F16, B16);
  run(129, false, F16, F16);
  run(700, false, B16, F32);
  run(4200, false, F16, F16);
  std::printf(bad ? "[FAIL] test_moe_fitq_relu2: %d problems\n" : "[PASS] test_moe_fitq_relu2\n", bad);
  return bad ? 1 : 0;
}
