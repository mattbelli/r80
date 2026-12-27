// SPDX-License-Identifier: Apache-2.0
// Checks onecat_gemm_fp8_tiles_int8 against the same sums of rounded numbers in FP64 on the CPU:
// all operations, uneven token counts, loud columns, sums far beyond the range of the fast path,
// shared inputs, matrices left in work memory, and that a token's results do not depend on the tokens
// around it. `test_fp8_tiles_int8 bench [tokens ...]` prints times of layer shapes.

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
#include <string>
#include <thread>
#include <vector>

#include "onecat/ops_fp8_tiles.h"
#include "onecat/runtime.h"
#include "sm8_test_util.cuh"

namespace {

using namespace sm8_test;

constexpr size_t kTileBytes = ONECAT_FP6_TILE_BYTES;
const auto kPlain = ONECAT_FP8_TILES_PLAIN;
const auto kSwiglu = ONECAT_FP8_TILES_SWIGLU;
const auto kPairs = ONECAT_FP8_TILES_PAIR_SUM;

enum class Data { kUsual, kOutliers, kCoherent, kNegative, kNeighbors };

struct Spec {
  int n;
  int k;
  int columns;  // of the input with one unit
  OnecatFp8TilesOp op = ONECAT_FP8_TILES_PLAIN;
  bool fp32 = false;
  bool add = false;
  int input = -1;  // of this part instead of its own
  int pad = 0;     // extra elements per row of input and output
};

// Columns [n, k] as the launch uses them: whole numbers times the unit of their row.
struct Matrix {
  std::vector<uint8_t> file;
  std::vector<double> exact, rounded;
  std::vector<double> unit;  // [n]
};

Matrix make_matrix(int n, int k, uint32_t seed, Data data) {
  Matrix m;
  m.file.resize(size_t(n) / 32 * (k / 64) * kTileBytes);
  m.exact.resize(size_t(n) * k);
  m.rounded.resize(size_t(n) * k);
  m.unit.resize(n);
  uint32_t rng = seed * 2654435761u + 1u;
  for (int row = 0; row < n; ++row) {
    // Among neighbors one row of the four that a lane has gives large sums.
    const bool same = data == Data::kCoherent || data == Data::kNegative ||
                      (data == Data::kNeighbors && row / 8 % 4 == 0);
    std::vector<int> e(k / 32), v(k);
    for (int& x : e) x = same ? 118 : 112 + int(next(rng) % 8) - (next(rng) % 16 == 0 ? 6 : 0);
    const int most = *std::max_element(e.begin(), e.end());
    m.unit[row] = std::ldexp(1.0, most - 131);
    for (int c = 0; c < k; ++c) {
      // Codes 0-15 are eighths, 16-23 quarters, 24-31 halves.
      const uint32_t code = same ? 31u : (next(rng) >> 9) & 0x3Fu;
      const int ex = (code >> 3) & 3, f = code & 7;
      const int whole = ex == 0 ? f : (8 + f) << (ex - 1);  // eighths
      const int d = most - e[c / 32];
      const double sign = (code & 0x20) != 0 ? -1.0 : 1.0;
      m.exact[size_t(row) * k + c] = sign * std::ldexp(double(whole), e[c / 32] - 130);
      m.rounded[size_t(row) * k + c] =
          sign * std::nearbyint(std::ldexp(double(whole), 1 - d)) * m.unit[row];
      uint8_t* const block = &m.file[(size_t(row / 32) * (k / 64) + c / 64) * kTileBytes];
      const int at = c % 64, shift = 6 * (at & 3);
      for (int i = 0; i < 3; ++i)
        block[(row % 32) * 48 + at / 4 * 3 + i] |= uint8_t((code << shift) >> (8 * i));
      block[32 * 48 + 2 * (row % 32) + (c % 64) / 32] = uint8_t(e[c / 32]);
    }
  }
  return m;
}

// One token of an input as the launch rounds it.
struct Token {
  std::vector<double> rounded;
  // The sum over its parts. A change of unit rounds the sum (by up to 0.5 of the new one), 1 - r
  // (0.375) and kWhole * (1 - r) (0.5); the inputs themselves are off by 0.29 * 35 * sqrt(128).
  double units = 0.0;
  double most = 0.0;   // largest unit
  // Units of the columns so close to the middle of two whole numbers that they may round the other
  // way on the card: it sums the RMS value in another order, so a unit differs in its last bits.
  double loose = 0.0;
};

Token round_token(const half* x, int k, int columns) {
  Token t;
  t.rounded.resize(k);
  double squares = 0.0;
  for (int c = 0; c < k; ++c) squares += double(__half2float(x[c])) * __half2float(x[c]);
  const float least = std::max(2.0f * float(std::sqrt(squares / k)), 1e-30f);
  float unit = 0.0f;
  for (int first = 0; first < k; first += columns) {
    float top = least;
    const int last = std::min(first + columns, k);
    for (int c = first; c < last; ++c) top = std::max(top, std::fabs(__half2float(x[c])));
    unit = std::max(top * (1.0f / 127.0f), 0.5f * unit);
    const float per_unit = 1.0f / unit;
    const float whole = 12582912.0f;  // as on the card: one rounding, inputs often lie in the middle
    for (int c = first; c < last; ++c) {
      t.rounded[c] = double(std::fma(__half2float(x[c]), per_unit, whole) - whole) * unit;
      const double exact = std::fabs(double(__half2float(x[c])) / unit);
      if (std::fabs(exact - std::floor(exact) - 0.5) < 1.0 / 16384.0) t.loose += unit;
    }
    t.units += unit;
    t.most = std::max(t.most, double(unit));
  }
  return t;
}

float make_input(uint32_t& rng, Data data, int token, int c) {
  switch (data) {
    case Data::kUsual:
      return gauss(rng) * 0.8f;
    case Data::kOutliers:  // A few columns 40 times as loud, one token silent
      return token == 2 ? 0.0f : gauss(rng) * (c % 331 == 7 ? 32.0f : 0.8f);
    case Data::kNeighbors:  // A few tokens fit the rows of large sums, the others change their unit all the time
      return token % 37 == 3 ? 1.0f : gauss(rng) * std::ldexp(1.0f, (c / 64 * 7 + token) % 5 - 2);
    default: {
      // All products have the same sign, and loudness goes up and down from part to part.
      const float loud = std::ldexp(1.0f, (c / 64 * 7 + token) % 5 - 2);
      return (data == Data::kNegative ? -1.0f : 1.0f) * loud *
             (1.0f - (next(rng) % 1024) / 4096.0f);
    }
  }
}

struct Launch {
  OnecatGemmFp8TilesInt8Desc d{};
  std::vector<std::unique_ptr<DevBuf>> own;
  void* dev(const void* from, size_t bytes) {
    own.push_back(std::make_unique<DevBuf>(bytes));
    if (from != nullptr) own.back()->put(from);
    return own.back()->p;
  }
};

int run_case(OnecatStream stream, const char* name, int m, const std::vector<Spec>& specs,
             Data data = Data::kUsual) {
  Launch l;
  l.d.base.m = m;
  std::vector<Matrix> mats;
  std::vector<std::vector<half>> inputs, before;
  uint32_t rng = 99u + m;
  for (size_t i = 0; i < specs.size(); ++i) {
    const Spec& s = specs[i];
    mats.push_back(make_matrix(s.n, s.k, 7u + unsigned(i) + s.k, data));
    const int64_t ldx = s.k + s.pad;
    OnecatFp8TilesPart& q = l.d.base.parts[i];
    OnecatFp8TilesInt8Part& w = l.d.parts[i];
    size_t weight_bytes = 0, code_bytes = 0;
    check_ok(onecat_gemm_fp8_tiles_int8_bytes(s.n, s.k, m, s.columns, &weight_bytes, &code_bytes),
             "bytes");
    if (s.input >= 0) {
      inputs.push_back(inputs[s.input]);
      q.input = l.d.base.parts[s.input].input;
      w.codes = l.d.parts[s.input].codes;
    } else {
      std::vector<half> x(size_t(m) * ldx, __float2half(9.0f));
      for (int t = 0; t < m; ++t)
        for (int c = 0; c < s.k; ++c) x[t * ldx + c] = __float2half(make_input(rng, data, t, c));
      q.input = l.dev(x.data(), x.size() * 2);
      w.codes = l.dev(nullptr, code_bytes);
      check_cuda(cudaMemset(w.codes, 0xFF, code_bytes), "memset");
      inputs.push_back(std::move(x));
    }
    w.weights = l.dev(nullptr, weight_bytes);
    w.input_columns = s.columns;
    const int outs = s.op == kPlain ? s.n : s.n / 2;
    std::vector<half> y(size_t(m) * (outs + s.pad) * (s.fp32 ? 2 : 1));
    for (auto& v : y) v = __float2half(gauss(rng) * 3.0f);
    void* tiles = l.dev(mats.back().file.data(), mats.back().file.size());
    check_ok(onecat_gemm_fp8_tiles_prepare(tiles, s.n, s.k, ONECAT_FP8_TILES_E2M3, stream),
             "tiles");
    q.tiles = tiles;
    q.output = l.dev(y.data(), y.size() * 2);
    q.input_stride = ldx;
    q.output_stride = outs + s.pad;
    q.n = s.n;
    q.k = s.k;
    q.op = s.op;
    q.out_dtype = s.fp32 ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16;
    q.add_to_output = s.add;
    q.code = ONECAT_FP8_TILES_E2M3;
    before.push_back(std::move(y));
  }
  l.d.base.num_parts = int(specs.size());
  // The second time the tiles are gone: the matrices must still lie in work memory.
  std::vector<std::vector<half>> got[2];
  for (int run = 0; run < 2; ++run) {
    for (size_t i = 0; i < specs.size(); ++i) {
      check_cuda(cudaMemcpy(l.d.base.parts[i].output, before[i].data(), before[i].size() * 2,
                            cudaMemcpyHostToDevice), "restore");
      l.d.parts[i].weights_ready = run;
      if (run == 1)
        check_cuda(cudaMemset(const_cast<void*>(l.d.base.parts[i].tiles), 0, mats[i].file.size()),
                   "forget");
    }
    check_cuda(cudaDeviceSynchronize(), "restore sync");
    check_ok(onecat_gemm_fp8_tiles_int8(&l.d, stream), name);
    check_ok(onecat_stream_sync(stream), "sync");
    for (size_t i = 0; i < specs.size(); ++i) {
      got[run].emplace_back(before[i].size());
      check_cuda(cudaMemcpy(got[run].back().data(), l.d.base.parts[i].output,
                            before[i].size() * 2, cudaMemcpyDeviceToHost), "read");
    }
  }
  int bad = 0;
  double worst = 0.0, off = 0.0, all = 0.0, largest = 0.0;
  for (size_t i = 0; i < specs.size(); ++i) {
    const Spec& s = specs[i];
    if (std::memcmp(got[0][i].data(), got[1][i].data(), got[0][i].size() * 2) != 0) {
      std::printf("  %s m=%d part %zu: two runs differ\n", name, m, i);
      ++bad;
    }
    const int outs = s.op == kPlain ? s.n : s.n / 2;
    const int64_t ldx = s.k + s.pad, ldo = outs + s.pad;
    const float* const got32 = reinterpret_cast<const float*>(got[0][i].data());
    const float* const old32 = reinterpret_cast<const float*>(before[i].data());
    struct Sum { double worst = 0, off = 0, all = 0, largest = 0; int bad = 0; };
    std::vector<Sum> sums(m);
    std::vector<std::thread> pool;
    for (int w = 0; w < 32; ++w)
      pool.emplace_back([&, w] {
        for (int t = w; t < m; t += 32) {
          const half* const x = &inputs[i][t * ldx];
          const Token token = round_token(x, s.k, s.columns);
          Sum& sum = sums[t];
          auto dot = [&](int row, double* noise, double* exact) {
            const Matrix& w8 = mats[i];
            double a = 0.0, size = 0.0, e = 0.0;
            for (int c = 0; c < s.k; ++c) {
              const double v = token.rounded[c] * w8.rounded[size_t(row) * s.k + c];
              a += v, size += std::fabs(v);
              e += double(__half2float(x[c])) * w8.exact[size_t(row) * s.k + c];
            }
            // A sum beyond 2^24 loses its last bits whenever its unit changes.
            *noise = w8.unit[row] * (1.375 * token.units + 120 * token.loose) + 4e-7 * size;
            *exact = e;
            sum.largest = std::max(sum.largest, std::fabs(a) / (w8.unit[row] * token.most));
            return a;
          };
          for (int o = 0; o < ldo; ++o) {
            const size_t at = size_t(t) * ldo + o;
            const double have = s.fp32 ? got32[at] : __half2float(got[0][i][at]);
            const double old = s.fp32 ? old32[at] : __half2float(before[i][at]);
            if (o >= outs) {
              sum.bad += have != old;
              continue;
            }
            double want, noise, exact;
            if (s.op == kPlain) {
              want = dot(o, &noise, &exact);
            } else {
              double sa, sb, ea, eb;
              const int row = o / 16 * 32 + o % 16;
              const double a = dot(row, &sa, &ea), b = dot(row + 16, &sb, &eb);
              if (s.op == kSwiglu) {
                const double gate = a / (1.0 + std::exp(-a));
                want = gate * b;
                noise = 1.1 * sa * (std::fabs(b) + sb) + std::fabs(gate) * sb;
                exact = ea / (1.0 + std::exp(-ea)) * eb;
              } else {
                want = a + b, noise = sa + sb, exact = ea + eb;
              }
            }
            if (s.add) want += old, exact += old;
            if (!s.fp32) want = std::min(std::max(want, -65504.0), 65504.0);
            if (!s.fp32) exact = std::min(std::max(exact, -65504.0), 65504.0);
            const double room =
                noise + (s.fp32 ? 1e-6 : 0.0004883) * std::fabs(want) * 1.001 + 6e-8;
            const double part = std::fabs(have - want) / room;
            sum.worst = std::max(sum.worst, std::isnan(part) ? 1e30 : part);
            sum.bad += !(part <= 1.0);
            sum.off += (have - exact) * (have - exact), sum.all += exact * exact;
          }
        }
      });
    for (auto& th : pool) th.join();
    for (const Sum& t : sums) {
      worst = std::max(worst, t.worst), largest = std::max(largest, t.largest);
      off += t.off, all += t.all, bad += t.bad;
    }
  }
  const double share = off / std::max(all, 1e-30);
  if (data == Data::kUsual && share > 6e-4) ++bad;
  std::printf("%s %-14s m=%-5d worst error %.3f of what is allowed, %d wrong; %.2fe-4 from the "
              "exact product, largest sum %.1f x 2^22\n",
              bad ? "!!" : "  ", name, m, worst, bad, share * 1e4, largest / 4194304.0);
  return bad != 0;
}

// What must be refused, and a token with numbers that are none.
int run_refusals(OnecatStream stream) {
  Launch l;
  const int n = 32, k = 128, m = 9;
  size_t weights = 0, codes = 0;
  check_ok(onecat_gemm_fp8_tiles_int8_bytes(n, k, m, 64, &weights, &codes), "bytes");
  Matrix mat = make_matrix(n, k, 5u, Data::kUsual);
  std::vector<half> x(size_t(m) * k, __float2half(0.5f));
  x[3 * k + 70] = __float2half(NAN);
  x[4 * k + 1] = __float2half(INFINITY);
  l.d.base.m = m;
  l.d.base.num_parts = 1;
  void* const tiles = l.dev(mat.file.data(), mat.file.size());
  check_ok(onecat_gemm_fp8_tiles_prepare(tiles, n, k, ONECAT_FP8_TILES_E2M3, stream), "tiles");
  std::vector<float> y(size_t(m) * n);
  std::vector<half> y16(y.size());
  void* const out = l.dev(nullptr, y.size() * 4);
  l.d.base.parts[0] = {l.dev(x.data(), x.size() * 2), tiles, out, 0, 0, n, k, kPlain,
                       ONECAT_DTYPE_FP32, 0, ONECAT_FP8_TILES_E2M3};
  l.d.parts[0] = {l.dev(nullptr, weights), l.dev(nullptr, codes), 0, 64};
  int bad = 0;
  for (const bool fp32 : {false, true}) {
    l.d.base.parts[0].out_dtype = fp32 ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16;
    check_ok(onecat_gemm_fp8_tiles_int8(&l.d, stream), "refusals");
    check_ok(onecat_stream_sync(stream), "sync");
    void* const to = fp32 ? static_cast<void*>(y.data()) : y16.data();
    check_cuda(cudaMemcpy(to, out, y.size() * (fp32 ? 4 : 2), cudaMemcpyDeviceToHost), "read");
    for (int i = 0; i < m * n; ++i) {
      const float v = fp32 ? y[i] : __half2float(y16[i]);
      bad += std::isfinite(v) == (i / n == 3 || i / n == 4);
    }
  }
  if (bad != 0) std::printf("!! %d outputs hide or invent numbers that are none\n", bad);
  auto refused = [&](const char* what, auto change) {
    OnecatGemmFp8TilesInt8Desc d = l.d;
    change(d);
    const bool ok = onecat_gemm_fp8_tiles_int8(&d, stream) == ONECAT_ERR_INVALID_ARG;
    if (!ok) std::printf("!! not refused: %s\n", what);
    bad += !ok;
  };
  refused("E4M3", [](auto& d) { d.base.parts[0].code = ONECAT_FP8_TILES_E4M3; });
  refused("100 columns", [](auto& d) { d.parts[0].input_columns = 100; });
  refused("1024 columns", [](auto& d) { d.parts[0].input_columns = 1024; });
  refused("no room", [](auto& d) { d.parts[0].weights = nullptr; });
  refused("stride", [](auto& d) { d.base.parts[0].output_stride = n + 2; });
  refused("other input in the same room", [](auto& d) {
    d.base.num_parts = 2;
    d.base.parts[1] = d.base.parts[0], d.parts[1] = d.parts[0];
    d.base.parts[1].input = static_cast<const char*>(d.base.parts[0].input) + 16;
  });
  if (onecat_gemm_fp8_tiles_int8_bytes(32, 8256, 8, 64, &weights, &codes) != ONECAT_ERR_INVALID_ARG)
    ++bad;
  return bad != 0;
}

// The same tokens in launches of other lengths, so that others share a CTA with them, as on a card with more or fewer
// SMs. Not a bit of their results may change, though some of their neighbors leave the usual range of a sum.
int run_neighbors(OnecatStream stream) {
  const int n = 96, k = 8192, columns = 64, most = 1024;
  const Matrix mat = make_matrix(n, k, 11u, Data::kNeighbors);
  std::vector<half> x(size_t(most) * k);
  std::vector<std::thread> pool;
  for (int w = 0; w < 32; ++w)
    pool.emplace_back([&, w] {
      for (int t = w; t < most; t += 32) {
        uint32_t rng = 77u + unsigned(t) * 7919u;
        for (int c = 0; c < k; ++c) x[size_t(t) * k + c] = __float2half(make_input(rng, Data::kNeighbors, t, c));
      }
    });
  for (auto& th : pool) th.join();
  Launch l;
  size_t weights = 0, codes = 0;
  check_ok(onecat_gemm_fp8_tiles_int8_bytes(n, k, most, columns, &weights, &codes), "bytes");
  void* const tiles = l.dev(mat.file.data(), mat.file.size());
  check_ok(onecat_gemm_fp8_tiles_prepare(tiles, n, k, ONECAT_FP8_TILES_E2M3, stream), "tiles");
  std::vector<float> all(size_t(most) * n), some(all.size());
  const char* const input = static_cast<const char*>(l.dev(x.data(), x.size() * 2));
  void* const out = l.dev(nullptr, all.size() * 4);
  l.d.base.num_parts = 1;
  l.d.base.parts[0] = {input, tiles, out, 0, 0, n, k, kPlain, ONECAT_DTYPE_FP32, 0, ONECAT_FP8_TILES_E2M3};
  l.d.parts[0] = {l.dev(nullptr, weights), l.dev(nullptr, codes), 0, columns};
  auto run = [&](int first, int m, std::vector<float>& to) {
    l.d.base.m = m;
    l.d.base.parts[0].input = input + size_t(first) * k * 2;
    check_ok(onecat_gemm_fp8_tiles_int8(&l.d, stream), "neighbors");
    check_ok(onecat_stream_sync(stream), "sync");
    check_cuda(cudaMemcpy(to.data(), out, size_t(m) * n * 4, cudaMemcpyDeviceToHost), "read");
  };
  run(0, most, all);
  int bad = 0, tried = 0;
  for (const auto [first, m] : {std::pair{0, 704}, {0, 640}, {0, 290}, {0, 24}, {8, 1016}, {40, 333}, {104, 8}}) {
    run(first, m, some);
    for (int i = 0; i < m * n; ++i) bad += std::memcmp(&some[i], &all[size_t(first) * n + i], 4) != 0;
    tried += m * n;
  }
  std::printf("%s neighbors: %d of %d results depend on the tokens around them\n", bad ? "!!" : "  ", bad, tried);
  return bad != 0;
}

// Cycles through enough copies that every launch reads the tiles from memory, not the L2 cache.
void bench(OnecatStream stream, const char* name, const std::vector<Spec>& specs, int m) {
  size_t bytes = 0;
  for (const Spec& s : specs) bytes += size_t(s.n) / 32 * (s.k / 64) * kTileBytes;
  const size_t copies = size_t(160) * 1000 * 1000 / bytes + 1;
  DevBuf pool(bytes * copies), x(size_t(m) * 8192 * 2), y(size_t(m) * 8192 * 4);
  uint32_t rng = 5u;
  std::vector<uint8_t> tiles(pool.bytes);
  for (size_t i = 0; i < tiles.size(); ++i)
    tiles[i] = i % kTileBytes < 1536 ? uint8_t(next(rng) >> 9) : uint8_t(126 + next(rng) % 3);
  pool.put(tiles.data());
  std::vector<half> numbers(x.bytes / 2);
  for (auto& v : numbers) v = __float2half(gauss(rng));
  x.put(numbers.data());
  std::vector<std::unique_ptr<DevBuf>> room;
  OnecatGemmFp8TilesInt8Desc one{};
  one.base.m = m;
  for (const Spec& s : specs) {
    size_t weights = 0, codes = 0;
    check_ok(onecat_gemm_fp8_tiles_int8_bytes(s.n, s.k, m, s.columns, &weights, &codes), "bytes");
    room.push_back(std::make_unique<DevBuf>(weights));
    void* const at = room.back()->p;
    if (room.size() == 1) room.push_back(std::make_unique<DevBuf>(codes));
    one.parts[one.base.num_parts] = {at, room[1]->p, 0, s.columns};
    one.base.parts[one.base.num_parts++] = {x.p, nullptr, y.p, 0, 0, s.n, s.k, s.op,
                                            s.fp32 ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16, s.add,
                                            ONECAT_FP8_TILES_E2M3};
  }
  std::vector<OnecatGemmFp8TilesInt8Desc> desc(copies, one);
  size_t at = 0;
  for (auto& d : desc)
    for (int i = 0; i < d.base.num_parts; ++i) {
      d.base.parts[i].tiles = static_cast<char*>(pool.p) + at;
      at += size_t(specs[i].n) / 32 * (specs[i].k / 64) * kTileBytes;
    }
  auto time = [&](auto run) {
    double best = 1e30;
    for (int t = 0; t < 4; ++t) {
      check_ok(onecat_stream_sync(stream), "sync");
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < 12; ++r) check_ok(run(desc[(t * 12 + r) % copies]), name);
      check_ok(onecat_stream_sync(stream), "sync");
      const std::chrono::duration<double> s = std::chrono::steady_clock::now() - t0;
      best = std::min(best, s.count() / 12);
    }
    return best * 1e6;
  };
  const double old = time([&](auto& d) { return onecat_gemm_fp8_tiles(&d.base, stream); });
  const double first = time([&](auto& d) { return onecat_gemm_fp8_tiles_int8(&d, stream); });
  for (auto& d : desc)
    for (auto& w : d.parts) w.weights_ready = 1;
  const double again = time([&](auto& d) { return onecat_gemm_fp8_tiles_int8(&d, stream); });
  std::printf("[BENCH] %-12s m=%-4d FP16 inputs %6.1f us, INT8 %6.1f us, matrix unpacked before "
              "%6.1f us\n", name, m, old, first, again);
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  check_ok(onecat_session_create(0, &sess), "session_create");
  check_ok(onecat_stream_create(sess, 0, &stream), "stream_create");
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    std::vector<int> sizes;
    for (int i = 2; i < argc; ++i) sizes.push_back(std::max(1, std::atoi(argv[i])));
    if (sizes.empty()) sizes = {288, 512, 1024};
    for (int m : sizes) {
      bench(stream, "in", {{2048, 6144, 128}, {576, 6144, 128}}, m);
      bench(stream, "query", {{5632, 2048, 512}}, m);
      bench(stream, "out", {{6144, 5632, 512}}, m);
      bench(stream, "gates", {{2176, 6144, 512, kSwiglu}, {512, 6144, 512, kPairs, true}}, m);
      bench(stream, "down", {{6144, 1088, 64, kPlain, false, true}}, m);
    }
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "neighbors") == 0) return run_neighbors(stream);
  int bad = run_refusals(stream) + run_neighbors(stream);
  for (int m : {1, 3, 8, 11, 40, 127, 300, 1027}) {
    for (int columns : {64, 128, 256, 512})
      bad += run_case(stream, ("one, " + std::to_string(columns)).c_str(), m,
                      {{96, 1088, columns}});
    bad += run_case(stream, "one block", m, {{64, 64, 512}});
    bad += run_case(stream, "short", m, {{4096, 128, 64}});
    bad += run_case(stream, "wide", m, {{32, 8192, 64}});
    bad += run_case(stream, "swiglu", m, {{640, 2048, 512, kSwiglu, false, false, -1, 8}});
    bad += run_case(stream, "sum", m, {{512, 1536, 256, kPairs, true, false, -1, 16}});
    bad += run_case(stream, "add", m, {{1024, 640, 64, kPlain, false, true, -1, 24}});
    const std::vector<Spec> mixed = {{1024, 1536, 128},
                                     {576, 1536, 128, kPlain, true, false, 0},
                                     {128, 1536, 128, kPairs, false, false, 0},
                                     {96, 704, 512, kSwiglu, false, false, -1, 8},
                                     {160, 512, 64, kPlain, false, true}};
    bad += run_case(stream, "mixed", m, mixed);
    bad += run_case(stream, "outliers", m, mixed, Data::kOutliers);
    for (int columns : {64, 512}) {
      const std::vector<Spec> large = {{64, 8192, columns, kPlain, true},
                                       {128, 3072, columns, kPlain, true}};
      bad += run_case(stream, "coherent", m, large, Data::kCoherent);
      bad += run_case(stream, "all negative", m, large, Data::kNegative);
      bad += run_case(stream, "neighbors", m, large, Data::kNeighbors);
    }
  }
  std::printf(bad ? "[FAIL] test_fp8_tiles_int8: %d problems\n" : "[PASS] test_fp8_tiles_int8\n",
              bad);
  return bad ? 1 : 0;
}
