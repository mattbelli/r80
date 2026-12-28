// SPDX-License-Identifier: Apache-2.0
// Checks onecat_gemm_fp8_tiles against an FP64 product on the CPU: all operations, uneven
// token counts, strides, repeatability. Codes with block scales (ONECAT_LAYOUT_FP8_BLOCK32_TILES)
// have to give the same bits as ONECAT_LAYOUT_FP8_QPN8 in long steps.
// `test_fp8_tiles bench [tokens ...]` prints times of layer shapes.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "onecat/ops_fp8_tiles.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/runtime.h"
#include "sm8_test_util.cuh"

namespace {

using namespace sm8_test;

struct Spec {
  int n;
  int k;
  OnecatFp8TilesOp op = ONECAT_FP8_TILES_PLAIN;
  bool fp32 = false;
  bool add = false;
  int pad = 0;  // extra elements per row of input and output
  bool six = false;  // E2M3
  float loud = 1.0f;  // times the usual inputs
  bool blocks = false;  // E4M3_BLOCK32
};

double six_value(uint8_t c) {
  const int e = (c >> 3) & 3, f = c & 7;
  const double v = e == 0 ? f / 8.0 : std::ldexp(8 + f, e - 4);
  return (c & 0x20) ? -v : v;
}

double code_value(uint8_t c) {
  const int e = (c >> 3) & 15, f = c & 7;
  const double v = e == 0 ? std::ldexp(f, -9) : std::ldexp(8 + f, e - 10);
  return (c & 0x80) ? -v : v;
}

struct Matrix {
  std::vector<uint8_t> file;   // blocks in file order
  std::vector<double> value;   // [n, k]
  std::vector<float> scales;   // [n / 32, k / 32] with block scales
};

// Bytes of 64 numbers with their two scales.
size_t bytes_of(bool six) { return six ? 50 : 66; }

Matrix make_matrix(int n, int k, uint32_t seed, bool six) {
  Matrix m;
  const size_t codes = six ? 48 : 64, bytes = 32 * bytes_of(six);
  m.file.resize(size_t(n) * k / 64 * bytes_of(six));
  m.value.resize(size_t(n) * k);
  uint32_t rng = seed * 2654435761u + 1u;
  for (int t = 0; t < n / 32; ++t)
    for (int b = 0; b < k / 64; ++b) {
      uint8_t* const block = &m.file[(size_t(t) * (k / 64) + b) * bytes];
      for (int r = 0; r < 32; ++r)
        for (int h = 0; h < 2; ++h) {
          // Mostly scales like those of real weights, now and then the ends of the range.
          const uint32_t pick = next(rng) % 64;
          const int e = (pick == 0 ? 97 : pick == 1 ? 126 : 110 + int(pick % 10)) + (six ? 2 : 0);
          block[32 * codes + 2 * r + h] = uint8_t(e);
          for (int c = 0; c < 32; ++c) {
            uint8_t code = uint8_t(next(rng) >> 9);
            if (six) {
              code &= pick == 1 ? 0x27 : 0x3F;
              const int at = 32 * h + c, shift = 6 * (at & 3);
              uint8_t* const four = &block[r * codes + at / 4 * 3];
              for (int i = 0; i < 3; ++i)
                four[i] |= uint8_t((uint32_t(code) << shift) >> (8 * i));
              m.value[size_t(t * 32 + r) * k + b * 64 + at] =
                  six_value(code) * std::ldexp(1.0, e - 127);
              continue;
            }
            if ((code & 0x7F) == 0x7F) code ^= 1;  // not a number
            if (pick == 1) code &= 0x8F;           // keeps the largest scale's weights small
            block[r * 64 + 32 * h + c] = code;
            m.value[size_t(t * 32 + r) * k + b * 64 + 32 * h + c] =
                code_value(code) * std::ldexp(1.0, e - 127);
          }
        }
    }
  return m;
}

// Codes row by row with an FP32 scale per 32 rows and 32 columns. The scales of long steps are
// powers of two: other ones round twice there.
Matrix make_blocks(int n, int k, uint32_t seed, bool powers) {
  Matrix m;
  m.file.resize(size_t(n) * k);
  m.value.resize(size_t(n) * k);
  m.scales.resize(size_t(n) * k / 1024);
  uint32_t rng = seed * 2654435761u + 1u;
  std::vector<char> large(m.scales.size());
  for (size_t b = 0; b < m.scales.size(); ++b) {
    const uint32_t pick = next(rng) % 64;
    large[b] = pick == 1;
    m.scales[b] = std::ldexp(1.0f, pick == 0 ? -30 : pick == 1 ? -1 : int(pick % 10) - 17);
    if (!powers && pick % 3 == 0) m.scales[b] *= 1.375f;
  }
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < k; ++c) {
      const size_t at = size_t(r) * k + c, b = size_t(r / 32) * (k / 32) + c / 32;
      uint8_t code = uint8_t(next(rng) >> 9);
      if ((code & 0x7F) == 0x7F) code ^= 1;  // not a number
      if (large[b]) code &= 0x8F;            // keeps the largest scale's weights small
      m.file[at] = code;
      m.value[at] = code_value(code) * m.scales[b];
    }
  return m;
}

int run_case(OnecatStream stream, const char* name, int m, const std::vector<Spec>& specs) {
  OnecatGemmFp8TilesDesc d{};
  d.m = m;
  std::vector<std::unique_ptr<DevBuf>> own;
  std::vector<Matrix> mats;
  std::vector<std::vector<half>> inputs, before;
  uint32_t rng = 99u + m;
  for (const Spec& s : specs) {
    const uint32_t seed = 7u + unsigned(mats.size()) + s.k;
    mats.push_back(s.blocks ? make_blocks(s.n, s.k, seed, false)
                            : make_matrix(s.n, s.k, seed, s.six));
    const int64_t ldx = s.k + s.pad;
    std::vector<half> x(size_t(m) * ldx);
    for (auto& v : x) v = __float2half(gauss(rng) * 0.8f * s.loud);
    const int outs = s.op == ONECAT_FP8_TILES_PLAIN ? s.n : s.n / 2;
    const int64_t ldo = outs + s.pad;
    const size_t width = s.fp32 ? 2 : 1;
    std::vector<half> y(size_t(m) * ldo * width);
    for (auto& v : y) v = __float2half(gauss(rng) * 3.0f);
    auto dev = [&](const void* p, size_t bytes) {
      own.push_back(std::make_unique<DevBuf>(bytes));
      own.back()->put(p);
      return own.back()->p;
    };
    OnecatFp8TilesPart& q = d.parts[d.num_parts++];
    q.input = dev(x.data(), x.size() * 2);
    void* tiles = dev(mats.back().file.data(), mats.back().file.size());
    auto code = s.six ? ONECAT_FP8_TILES_E2M3 : ONECAT_FP8_TILES_E4M3;
    if (s.blocks) {
      code = ONECAT_FP8_TILES_E4M3_BLOCK32;
      q.scales = dev(mats.back().scales.data(), mats.back().scales.size() * 4);
      own.push_back(std::make_unique<DevBuf>(mats.back().file.size()));
      check_ok(onecat_gemm_fp8_tiles_from_rows(tiles, own.back()->p, s.n, s.k, stream), "rows");
      tiles = own.back()->p;
    } else {
      check_ok(onecat_gemm_fp8_tiles_prepare(tiles, s.n, s.k, code, stream), "prepare");
    }
    q.tiles = tiles;
    q.output = dev(y.data(), y.size() * 2);
    q.input_stride = ldx;
    q.output_stride = ldo;
    q.n = s.n;
    q.k = s.k;
    q.op = s.op;
    q.out_dtype = s.fp32 ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16;
    q.add_to_output = s.add;
    q.code = code;
    inputs.push_back(std::move(x));
    before.push_back(std::move(y));
  }
  std::vector<std::vector<half>> got[2];
  for (auto& run : got) {
    for (size_t i = 0; i < specs.size(); ++i)
      check_cuda(cudaMemcpy(d.parts[i].output, before[i].data(), before[i].size() * 2,
                            cudaMemcpyHostToDevice), "restore");
    check_cuda(cudaDeviceSynchronize(), "restore sync");
    check_ok(onecat_gemm_fp8_tiles(&d, stream), name);
    check_ok(onecat_stream_sync(stream), "sync");
    for (size_t i = 0; i < specs.size(); ++i) {
      run.emplace_back(before[i].size());
      check_cuda(cudaMemcpy(run.back().data(), d.parts[i].output, before[i].size() * 2,
                            cudaMemcpyDeviceToHost), "read");
    }
  }
  int bad = 0;
  double worst = 0.0;
  for (size_t i = 0; i < specs.size(); ++i) {
    const Spec& s = specs[i];
    if (std::memcmp(got[0][i].data(), got[1][i].data(), got[0][i].size() * 2) != 0) {
      std::printf("  %s m=%d part %zu: two runs differ\n", name, m, i);
      ++bad;
    }
    const bool pairs = s.op != ONECAT_FP8_TILES_PLAIN;
    const int outs = pairs ? s.n / 2 : s.n;
    const int64_t ldx = s.k + s.pad, ldo = outs + s.pad;
    const float* const got32 = reinterpret_cast<const float*>(got[0][i].data());
    const float* const old32 = reinterpret_cast<const float*>(before[i].data());
    std::vector<double> worst_of(m, 0.0);
    std::vector<int> bad_of(m, 0);
    std::vector<std::thread> pool;
    const int workers = 32;
    for (int w = 0; w < workers; ++w)
      pool.emplace_back([&, w] {
        std::vector<double> x(s.k);
        for (int t = w; t < m; t += workers) {
          for (int c = 0; c < s.k; ++c) x[c] = __half2float(inputs[i][t * ldx + c]);
          auto dot = [&](int row, double* noise) {
            const double* const v = &mats[i].value[size_t(row) * s.k];
            double sum = 0.0, all = 0.0, cut = 0.0;
            for (int c = 0; c < s.k; ++c) {
              sum += x[c] * v[c];
              // Long steps multiply with E2M3 weights in FP16, off by up to 2^-25 below 2^-21.
              all += std::fabs(x[c] * v[c]) + (s.six ? 0.03 * std::fabs(x[c]) : 0.0);
              // The tensor instruction cuts every partial sum of 16 products towards zero.
              if (c % 16 == 15) cut += std::fabs(sum) * std::ldexp(1.0, -23);
            }
            *noise = 1e-6 * all + cut;
            return sum;
          };
          for (int o = 0; o < ldo; ++o) {
            const size_t at = size_t(t) * ldo + o;
            if (o >= outs) {
              const bool same = s.fp32 ? got32[at] == old32[at]
                                       : __half2float(got[0][i][at]) == __half2float(before[i][at]);
              bad_of[t] += !same;
              continue;
            }
            double want, noise;
            if (pairs) {
              double sa, sb;
              const int row = o / 16 * 32 + o % 16;
              const double a = dot(row, &sa), b = dot(row + 16, &sb);
              if (s.op == ONECAT_FP8_TILES_SWIGLU) {
                const double gate = a / (1.0 + std::exp(-a));
                want = gate * b;
                noise = 1.1 * sa * std::fabs(b) + std::fabs(gate) * sb;
              } else {
                want = a + b;
                noise = sa + sb;
              }
            } else {
              want = dot(o, &noise);
            }
            if (s.add) want += __half2float(before[i][at]);
            if (!s.fp32) want = std::min(std::max(want, -65504.0), 65504.0);
            const double have = s.fp32 ? got32[at] : __half2float(got[0][i][at]);
            const double room = noise + (s.fp32 ? 1e-6 : 0.0004883) * std::fabs(want) * 1.001 + 6e-8;
            const double off = std::fabs(have - want) / room;
            worst_of[t] = std::max(worst_of[t], std::isnan(off) ? 1e30 : off);
            bad_of[t] += !(off <= 1.0);
          }
        }
      });
    for (auto& th : pool) th.join();
    for (int t = 0; t < m; ++t) {
      worst = std::max(worst, worst_of[t]);
      bad += bad_of[t];
    }
  }
  std::printf("%s %-10s m=%-5d worst error %.3f of what rounding allows, %d wrong\n",
              bad ? "!!" : "  ", name, m, worst, bad);
  return bad != 0;
}

// onecat_gemm_fp8 with the same weight in both orders. Steps of more than 256 tokens unpack the
// tiles into the workspace, `room` rows at a time; without one they go through in parts of 256.
int run_long(OnecatSession sess, OnecatStream stream, int m, int n, int k, int room) {
  const Matrix a = make_blocks(n, k, 5u + n, true);
  uint32_t rng = 3u + m;
  std::vector<half> x(size_t(m) * k), got[2];
  for (auto& v : x) v = __float2half(gauss(rng) * 0.8f);
  DevBuf rows(a.file.size()), codes(a.file.size()), scales(a.scales.size() * 4), in(x.size() * 2);
  DevBuf out(size_t(m) * n * 2), work(size_t(std::max(room, 1)) * k * 2);
  rows.put(a.file.data());
  scales.put(a.scales.data());
  in.put(x.data());
  auto read = [&](std::vector<half>& to) {
    check_ok(onecat_stream_sync(stream), "sync");
    to.resize(size_t(m) * n);
    check_cuda(cudaMemcpy(to.data(), out.p, out.bytes, cudaMemcpyDeviceToHost), "read");
  };
  OnecatGemmFp8Desc d{};
  d.input = in.p;
  d.weight_codes = codes.p;
  d.weight_scales = static_cast<const float*>(scales.p);
  d.output = out.p;
  d.workspace = room > 0 ? work.p : nullptr;
  d.workspace_bytes = room > 0 ? work.bytes : 0;
  d.m = m;
  d.n = n;
  d.k = k;
  d.block_n = d.block_k = 32;
  check_ok(onecat_gemm_fp8_tiles_from_rows(rows.p, codes.p, n, k, stream), "rows");
  d.layout = ONECAT_LAYOUT_FP8_BLOCK32_TILES;
  check_ok(onecat_gemm_fp8(sess, &d, stream), "tiles");
  read(got[0]);
  if (room > 0) {
    check_ok(onecat_moe_fp8_qpn8_prepack(rows.p, codes.p, 1, n, k, stream), "qpn8");
    d.layout = ONECAT_LAYOUT_FP8_QPN8;
    check_ok(onecat_gemm_fp8(sess, &d, stream), "qpn8");
  } else {
    for (int at = 0; at < m; at += 256) {
      OnecatGemmFp8TilesDesc t{};
      t.m = std::min(256, m - at);
      t.num_parts = 1;
      t.parts[0] = {static_cast<half*>(in.p) + size_t(at) * k, codes.p,
                    static_cast<half*>(out.p) + size_t(at) * n, 0, 0, n, k, ONECAT_FP8_TILES_PLAIN,
                    ONECAT_DTYPE_FP16, 0, ONECAT_FP8_TILES_E4M3_BLOCK32, scales.p};
      check_ok(onecat_gemm_fp8_tiles(&t, stream), "parts");
    }
  }
  read(got[1]);
  const bool same = std::memcmp(got[0].data(), got[1].data(), out.bytes) == 0;
  std::printf("%s long       m=%-5d %d x %d, room for %d rows: %s\n", same ? "  " : "!!", m, n, k,
              room, same ? "same bits" : "DIFFERENT");
  return !same;
}

// Cycles through enough weight copies that every launch reads memory, not the L2 cache.
void bench(OnecatStream stream, const char* name, const std::vector<Spec>& specs, int m) {
  size_t bytes = 0;
  double cells = 0.0;
  for (const Spec& s : specs) {
    bytes += size_t(s.n) * s.k / 64 * bytes_of(s.six);
    cells += double(s.n) * s.k;
  }
  const size_t copies = size_t(400) * 1000 * 1000 / bytes + 1;
  DevBuf pool((bytes + 64 * specs.size()) * copies), x(size_t(m) * 8192 * 2), y(size_t(m) * 16384 * 2);
  check_cuda(cudaMemset(pool.p, 0x35, pool.bytes), "memset");
  check_cuda(cudaMemset(x.p, 0x2C, x.bytes), "memset");
  char* at = static_cast<char*>(pool.p);
  std::vector<OnecatGemmFp8TilesDesc> desc(copies);
  for (auto& d : desc) {
    d = OnecatGemmFp8TilesDesc{};
    d.m = m;
    for (const Spec& s : specs) {
      d.parts[d.num_parts++] = {x.p, at, y.p, 0, 0, s.n, s.k, s.op,
                                s.fp32 ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16, s.add,
                                s.six ? ONECAT_FP8_TILES_E2M3 : ONECAT_FP8_TILES_E4M3};
      at += (size_t(s.n) * s.k / 64 * bytes_of(s.six) + 15) / 16 * 16;
    }
  }
  size_t turn = 0;
  const int reps = m > 256 ? 20 : 200;
  double best = 1e30;
  for (int t = 0; t < 5; ++t) {
    check_ok(onecat_stream_sync(stream), "sync");
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r)
      check_ok(onecat_gemm_fp8_tiles(&desc[turn++ % copies], stream), name);
    check_ok(onecat_stream_sync(stream), "sync");
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps);
  }
  std::printf("[BENCH] %-12s m=%-4d %7.1f us  %6.0f GB/s  %6.1f TMAC/s\n", name, m, best * 1e6,
              bytes / best / 1e9, cells * m / best / 1e12);
}

Spec six(Spec s) {
  s.six = true;
  return s;
}

Spec blocks(Spec s) {
  s.blocks = true;
  return s;
}

int refused(const char* what, OnecatStatus have, OnecatStatus want) {
  if (have != want) std::printf("!! %s: status %d instead of %d\n", what, int(have), int(want));
  return have != want;
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  check_ok(onecat_session_create(0, &sess), "session_create");
  check_ok(onecat_stream_create(sess, 0, &stream), "stream_create");
  const auto kSwiglu = ONECAT_FP8_TILES_SWIGLU;
  const auto kPairs = ONECAT_FP8_TILES_PAIR_SUM;
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    std::vector<int> sizes;
    for (int i = 2; i < argc; ++i) sizes.push_back(std::max(1, std::atoi(argv[i])));
    if (sizes.empty()) sizes = {1, 4, 8, 16, 32, 64, 128, 256, 512, 2048, 4096};
    for (int m : sizes) {
      bench(stream, "in", {{2048, 6144}, {576, 6144}}, m);
      bench(stream, "in+index", {{2048, 6144}, {576, 6144}, {128, 6144}, {64, 6144, kPairs}}, m);
      bench(stream, "query", {{5376, 2048}}, m);
      bench(stream, "query+index", {{5376, 2048}, {4096, 2048}}, m);
      bench(stream, "out", {{6144, 5376}}, m);
      bench(stream, "gates", {{1280, 6144, kSwiglu}, {512, 6144, kPairs, true}}, m);
      bench(stream, "down", {{6144, 640, ONECAT_FP8_TILES_PLAIN, false, true}}, m);
      bench(stream, "router", {{512, 6144, kPairs, true}}, m);
      bench(stream, "index", {{128, 6144}, {64, 6144, kPairs}}, m);
      bench(stream, "dense up", {{9216, 6144, kSwiglu}}, m);
      std::printf("the large ones in six bits:\n");
      bench(stream, "in", {six({2048, 6144}), six({576, 6144})}, m);
      bench(stream, "query", {six({5376, 2048})}, m);
      bench(stream, "out", {six({6144, 5376})}, m);
      bench(stream, "down", {six({6144, 640, ONECAT_FP8_TILES_PLAIN, false, true})}, m);
    }
    return 0;
  }
  int bad = 0;
  for (int m : {1, 3, 8, 11, 16, 40, 256, 300, 1027}) {
    bad += run_case(stream, "one", m, {{64, 1024}});
    bad += run_case(stream, "short", m, {{4096, 64}});
    bad += run_case(stream, "swiglu", m, {{640, 2048, kSwiglu, false, false, 8}});
    bad += run_case(stream, "sum", m, {{512, 1536, kPairs, true, false, 16}});
    bad += run_case(stream, "add", m, {{1024, 640, ONECAT_FP8_TILES_PLAIN, false, true, 24}});
    bad += run_case(stream, "many", m,
                    {{5568, 640, ONECAT_FP8_TILES_PLAIN, false, true, 8}, {256, 384, kSwiglu}});
    bad += run_case(stream, "mixed", m,
                    {{2048, 1536}, {576, 1536, ONECAT_FP8_TILES_PLAIN, true}, {128, 768, kPairs},
                     {96, 704, kSwiglu}, {32, 64}, {160, 512, ONECAT_FP8_TILES_PLAIN, false, true}});
    bad += run_case(stream, "loud", m, {{640, 2048, kSwiglu, false, false, 8, false, 300.0f}});
    bad += run_case(stream, "six", m, {six({64, 1024})});
    bad += run_case(stream, "six short", m, {six({4096, 64})});
    bad += run_case(stream, "six swiglu", m, {six({640, 2048, kSwiglu, false, false, 8})});
    bad += run_case(stream, "six loud", m, {{640, 2048, kSwiglu, false, false, 8, true, 300.0f}});
    bad += run_case(stream, "six many", m,
                    {six({5568, 640, ONECAT_FP8_TILES_PLAIN, false, true, 8}), {256, 384, kSwiglu}});
    bad += run_case(stream, "six mixed", m,
                    {six({2048, 1536}), six({576, 1536, ONECAT_FP8_TILES_PLAIN, true}),
                     {128, 768, kPairs}, six({96, 704, kSwiglu}), {32, 64},
                     six({160, 512, ONECAT_FP8_TILES_PLAIN, false, true})});
    if (m > 256) continue;
    const auto kPlain = ONECAT_FP8_TILES_PLAIN;
    bad += run_case(stream, "blocks", m, {blocks({1280, 5120}), blocks({512, 5120})});
    bad += run_case(stream, "blocks one", m, {blocks({64, 1024})});
    bad += run_case(stream, "blocks low", m, {blocks({4096, 64})});
    bad += run_case(stream, "blocks pad", m,
                    {blocks({1024, 4096, kPlain, false, false, 2048}),
                     blocks({96, 704, kPlain, true, false, 8})});
    bad += run_case(stream, "blocks ops", m,
                    {blocks({640, 2048, kSwiglu, false, false, 8}), blocks({128, 768, kPairs, true}),
                     blocks({160, 512, kPlain, false, true}), blocks({32, 64})});
  }
  for (int m : {257, 640, 1024})
    for (int room : {0, 32, 96, 1280}) bad += run_long(sess, stream, m, 1280, 1024, room);
  bad += run_long(sess, stream, 1024, 5120, 3072, 5120);
  OnecatGemmFp8TilesDesc d{};
  d.m = 1;
  if (onecat_gemm_fp8_tiles(&d, stream) != ONECAT_ERR_INVALID_ARG) ++bad;
  if (onecat_gemm_fp8_tiles_prepare(nullptr, 32, 64, ONECAT_FP8_TILES_E4M3, stream) !=
      ONECAT_ERR_INVALID_ARG)
    ++bad;
  {
    DevBuf b(1 << 20);
    const auto kBlock32 = ONECAT_FP8_TILES_E4M3_BLOCK32;
    d.num_parts = 1;
    d.parts[0] = {b.p, b.p, b.p, 0, 0, 32, 64, ONECAT_FP8_TILES_PLAIN, ONECAT_DTYPE_FP16, 0,
                  kBlock32, b.p};
    d.m = 257;
    bad += refused("too many tokens", onecat_gemm_fp8_tiles(&d, stream), ONECAT_ERR_UNSUPPORTED);
    d.m = 1;
    d.parts[0].scales = nullptr;
    bad += refused("no scales", onecat_gemm_fp8_tiles(&d, stream), ONECAT_ERR_INVALID_ARG);
    d.parts[0].scales = b.p;
    d.parts[1] = d.parts[0];
    d.parts[1].code = ONECAT_FP8_TILES_E4M3;
    d.num_parts = 2;
    bad += refused("two kinds", onecat_gemm_fp8_tiles(&d, stream), ONECAT_ERR_INVALID_ARG);
    char* const to = static_cast<char*>(b.p) + (1 << 19);
    bad += refused("48 rows", onecat_gemm_fp8_tiles_from_rows(b.p, to, 48, 64, stream),
                   ONECAT_ERR_INVALID_ARG);
    bad += refused("in place", onecat_gemm_fp8_tiles_from_rows(b.p, b.p, 32, 64, stream),
                   ONECAT_ERR_INVALID_ARG);
  }
  std::printf(bad ? "[FAIL] test_fp8_tiles: %d problems\n" : "[PASS] test_fp8_tiles\n", bad);
  return bad ? 1 : 0;
}
