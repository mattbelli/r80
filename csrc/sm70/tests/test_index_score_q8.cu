// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — CTest: the 32-head indexer scorer with INT8 queries (mla_indexer_q8.cu) against exact integer math.
// `bench` prints its time next to that of the scorer with FP16 queries, both on keys that no cache holds.
// Usage: test_index_score_q8 [filter | bench]

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kHeads = 32, kDim = 128;

#define REQUIRE(cond)                                                                         \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::printf("[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, onecat_last_error()); \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

template <typename T>
struct Buf {
  OnecatSession sess;
  T* ptr = nullptr;
  size_t n;
  Buf(OnecatSession s, size_t count) : sess(s), n(std::max<size_t>(count, 1)) {
    void* raw = nullptr;
    REQUIRE(onecat_vram_alloc(sess, n * sizeof(T), &raw) == ONECAT_OK);
    ptr = static_cast<T*>(raw);
  }
  ~Buf() { onecat_vram_free(sess, ptr); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  void put(const std::vector<T>& h, OnecatStream st, size_t at = 0) {
    REQUIRE(at + h.size() <= n);
    REQUIRE(onecat_memcpy_h2d_async(ptr + at, h.data(), h.size() * sizeof(T), st) == ONECAT_OK);
    REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
  }
  std::vector<T> get(OnecatStream st) const {
    std::vector<T> h(n);
    REQUIRE(onecat_memcpy_d2h_async(h.data(), ptr, n * sizeof(T), st) == ONECAT_OK);
    REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
    return h;
  }
};

struct Case {
  const char* name;
  int seqs, rows, keys;  // rows are dealt to the sequences in equal runs; sequence s has keys - 100 * s keys
  int first_pos;         // position of the first row of each run; negative counts from the end
  int page;
  int stride;  // 0: smallest that holds all keys
};

struct Setup {
  std::vector<int32_t> table, t2s, pos;
  std::vector<int8_t> k, q;
  std::vector<float> ks, w;
  int blocks, phys, stride;
};

Setup make(const Case& c) {
  std::mt19937 rng(11);
  Setup s;
  s.blocks = (c.keys + c.page - 1) / c.page + 1;
  s.phys = c.seqs * s.blocks + 1;
  s.stride = c.stride > 0 ? c.stride : (c.keys + 63) / 64 * 64;
  std::vector<int32_t> order(s.phys - 1);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  s.table.assign(static_cast<size_t>(c.seqs) * s.blocks, s.phys - 1);
  for (int q = 0, at = 0; q < c.seqs; ++q) {
    for (int b = 0; b * c.page < c.keys - 100 * q; ++b) s.table[q * s.blocks + b] = order[at++];
  }
  const int run = (c.rows + c.seqs - 1) / c.seqs;
  for (int r = 0; r < c.rows; ++r) {
    s.t2s.push_back(r / run);
    s.pos.push_back((c.first_pos < 0 ? c.keys - 100 * (r / run) + c.first_pos : c.first_pos) + r % run);
  }
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::uniform_real_distribution<float> scale(0.02f, 0.04f);
  const auto value = [&] { return static_cast<int8_t>(std::lround(std::clamp(40.0f * gauss(rng), -127.0f, 127.0f))); };
  s.k.resize(static_cast<size_t>(s.phys) * c.page * kDim);
  std::vector<int8_t> some(1 << 20);
  for (auto& x : some) x = value();
  for (size_t i = 0; i < s.k.size(); i += kDim) std::memcpy(&s.k[i], &some[rng() % (some.size() - kDim)], kDim);
  // The largest values must not overflow anything: a few rows of 127s.
  for (size_t i = 0; i + kDim <= s.k.size(); i += 997 * kDim) std::fill_n(&s.k[i], kDim, static_cast<int8_t>(i % 2 ? -127 : 127));
  for (size_t i = 0; i < s.k.size() / kDim; ++i) s.ks.insert(s.ks.end(), 2, scale(rng));
  s.q.resize(static_cast<size_t>(c.rows) * kHeads * kDim);
  for (auto& x : s.q) x = value();
  std::fill_n(s.q.begin(), kDim, static_cast<int8_t>(127));
  for (int i = 0; i < c.rows * kHeads; ++i) s.w.push_back(4e-4f * gauss(rng));
  return s;
}

void fill(OnecatMlaIndexInt8Desc& d, const Case& c, const Setup& s) {
  d.num_seqs = c.seqs;
  d.num_rows = c.rows;
  d.idx_heads = kHeads;
  d.page_size_comp = c.page;
  d.max_blocks_per_seq = d.max_owned_blocks = s.blocks;
  d.ratio = 1;
  d.max_comp_len = c.keys;
  d.score_stride = s.stride;
  d.dcp_size = 1;
  d.virtual_dummy_block = d.phys_dummy_block = s.phys - 1;
}

bool run(OnecatSession sess, OnecatStream st, const Case& c) {
  const Setup s = make(c);
  Buf<int8_t> d_k(sess, s.k.size()), d_q(sess, s.q.size());
  Buf<float> d_ks(sess, s.ks.size()), d_w(sess, s.w.size());
  Buf<int32_t> d_table(sess, s.table.size()), d_t2s(sess, s.t2s.size()), d_pos(sess, s.pos.size());
  Buf<int32_t> d_owned(sess, s.table.size()), d_counts(sess, c.seqs);
  const size_t cells = static_cast<size_t>(c.rows) * s.stride;
  Buf<__half> d_out(sess, cells + 64);
  d_k.put(s.k, st); d_q.put(s.q, st); d_ks.put(s.ks, st); d_w.put(s.w, st);
  d_table.put(s.table, st); d_t2s.put(s.t2s, st); d_pos.put(s.pos, st);
  const __half mark = __float2half_rn(12345.0f);
  d_out.put(std::vector<__half>(cells + 64, mark), st);
  OnecatMlaIndexInt8Desc d{};
  fill(d, c, s);
  d.q_idx_fp16 = d_q.ptr; d.k_idx_cache_i8 = d_k.ptr; d.k_idx_scales_fp32 = d_ks.ptr; d.q_weights_fp32 = d_w.ptr;
  d.block_table = d_table.ptr; d.token_to_seq = d_t2s.ptr; d.positions = d_pos.ptr;
  d.out_scores_fp16 = d_out.ptr; d.out_owned_lb = d_owned.ptr; d.out_owned_counts = d_counts.ptr;
  d.q_is_ag_layout = 2;
  REQUIRE(onecat_attn_mla_index_score_int8_dcp(sess, &d, st) == ONECAT_OK);
  const auto got = d_out.get(st);
  size_t checked = 0, mask = 0, far = 0;
  double worst = 0.0;
  const size_t every = std::max<size_t>(1, cells / 40000);
  for (int r = 0; r < c.rows; ++r) {
    const int q = s.t2s[r], len = c.keys - 100 * q;
    for (int col = 0; col < std::min(s.stride, (len + c.page - 1) / c.page * c.page); ++col) {
      const float x = __half2float(got[static_cast<size_t>(r) * s.stride + col]);
      if (col > s.pos[r]) {
        mask += !(std::isinf(x) && x < 0.0f);
        continue;
      }
      mask += !std::isfinite(x) || x == __half2float(mark);
      if ((static_cast<size_t>(r) * s.stride + col) % every != 0) continue;
      const size_t row = static_cast<size_t>(s.table[q * s.blocks + col / c.page]) * c.page + col % c.page;
      double sum = 0.0, weights = 0.0;
      for (int h = 0; h < kHeads; ++h) {
        const int8_t *a = &s.q[(static_cast<size_t>(r) * kHeads + h) * kDim], *b = &s.k[row * kDim];
        int dot = 0;
        for (int i = 0; i < kDim; ++i) dot += a[i] * b[i];
        sum += static_cast<double>(s.w[r * kHeads + h]) * std::max(dot, 0);
        weights += std::fabs(s.w[r * kHeads + h]);
      }
      // Half a step of FP16, and the FP32 sums that carry 2^23 for every head.
      const double ref = sum * s.ks[2 * row], bound = std::fabs(ref) / 2048 + 3e-8 + 2.0 * weights * s.ks[2 * row];
      const double error = std::fabs(x - ref) / bound;
      worst = std::max(worst, error);
      far += !(error <= 1.0);
      ++checked;
    }
  }
  for (size_t i = cells; i < cells + 64; ++i) mask += __half2float(got[i]) != __half2float(mark);  // nothing past the end
  const bool good = mask == 0 && far == 0 && (checked > 500 || (c.rows == 1 && s.pos[0] == 0 && checked == 1));
  std::printf("[%s] %-24s %7zu checked, largest error %.2f of the bound, %zu too far, %zu wrong marks\n", good ? "PASS" : "FAIL",
              c.name, checked, worst, far, mask);
  return good;
}

// Time per launch in microseconds, walking over enough copies of the keys that none is in a cache.
void bench(OnecatSession sess, OnecatStream st, int keys, int rows) {
  const Case c{"bench", 1, rows, keys, -rows, 64, 0};
  const Setup s = make(c);
  const size_t copies = std::clamp<size_t>((192u << 20) / s.k.size(), 3, 48);
  Buf<int8_t> d_k(sess, s.k.size() * copies), d_q(sess, s.q.size());
  Buf<float> d_ks(sess, s.ks.size() * copies), d_w(sess, s.w.size());
  for (size_t i = 0; i < copies; ++i) {
    d_k.put(s.k, st, i * s.k.size());
    d_ks.put(s.ks, st, i * s.ks.size());
  }
  std::vector<__half> wide;
  for (int8_t x : s.q) wide.push_back(__float2half_rn(x));
  Buf<__half> d_wide(sess, wide.size()), d_out(sess, static_cast<size_t>(rows) * s.stride);
  Buf<int32_t> d_table(sess, s.table.size()), d_t2s(sess, rows), d_pos(sess, rows), d_owned(sess, s.table.size()), d_counts(sess, 1);
  d_q.put(s.q, st); d_w.put(s.w, st); d_wide.put(wide, st);
  d_table.put(s.table, st); d_t2s.put(s.t2s, st); d_pos.put(s.pos, st);
  OnecatMlaIndexInt8Desc d{};
  fill(d, c, s);
  d.q_weights_fp32 = d_w.ptr;
  d.block_table = d_table.ptr; d.token_to_seq = d_t2s.ptr; d.positions = d_pos.ptr;
  d.out_scores_fp16 = d_out.ptr; d.out_owned_lb = d_owned.ptr; d.out_owned_counts = d_counts.ptr;
  double us[2];
  for (const bool narrow : {true, false}) {
    d.q_idx_fp16 = narrow ? static_cast<const void*>(d_q.ptr) : d_wide.ptr;
    size_t at = 0;
    const auto launch = [&](bool first) {
      d.q_is_ag_layout = (narrow ? 2 : 0) | (first ? 0 : 0x10);
      d.k_idx_cache_i8 = d_k.ptr + at * s.k.size();
      d.k_idx_scales_fp32 = d_ks.ptr + at * s.ks.size();
      at = (at + 1) % copies;
      REQUIRE(onecat_attn_mla_index_score_int8_dcp(sess, &d, st) == ONECAT_OK);
    };
    for (int i = 0; i < 3; ++i) launch(i == 0);
    REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
    const int reps = std::clamp(static_cast<int>(4e10 / (4096.0 * keys * rows)), 6, 200);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) launch(false);
    REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
    us[narrow] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
  }
  std::printf("%7d keys %5d rows: %9.1f us (%5.1f TMAC/s)   FP16 queries %9.1f us   %.1fx\n", keys, rows, us[1],
              4096.0 * keys * rows / us[1] * 1e-6, us[0], us[0] / us[1]);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string filter = argc > 1 ? argv[1] : "";
  OnecatSession sess = nullptr;
  OnecatStream st = nullptr;
  REQUIRE(onecat_session_create(0, &sess) == ONECAT_OK);
  REQUIRE(onecat_stream_create(sess, 0, &st) == ONECAT_OK);
  int failed = 0, ran = 0;
  if (filter == "bench") {
    for (const int keys : {30000, 150000}) {
      for (const int rows : {1, 4, 8, 16, 64, 512, 2048}) bench(sess, st, keys, rows);
    }
    ran = 1;
  } else {
    const Case cases[] = {
        {"one_token", 1, 1, 3000, -1, 64, 0},        {"first_token", 1, 1, 40, 0, 16, 64},
        {"verify_8", 1, 8, 6700, -8, 64, 0},         {"middle_7", 1, 7, 5000, 2100, 32, 0},
        {"start_100", 1, 100, 2048, 0, 64, 0},       {"users_2x8", 2, 16, 6000, -8, 64, 0},
        {"users_3_uneven", 3, 7, 4100, -3, 64, 0},   {"users_4x4_stride", 4, 16, 9000, -4, 16, 16384},
        {"users_5_long", 5, 330, 3000, 1500, 64, 0}, {"chunk_65", 1, 65, 9000, 4000, 256, 0},
        {"chunk_1024", 1, 1024, 13400, -1024, 64, 0}, {"one_token_at_200K", 1, 1, 200000, -1, 64, 0},
    };
    for (const Case& c : cases) {
      if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) continue;
      ++ran;
      failed += run(sess, st, c) ? 0 : 1;
    }
  }
  onecat_stream_destroy(st);
  onecat_session_destroy(sess);
  std::printf("%s: %d cases, %d failed\n", failed || !ran ? "[FAIL]" : "[PASS] test_index_score_q8", ran, failed);
  return failed || !ran ? 1 : 0;
}
