// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — CTest: the 8-head indexer scorer (mla_indexer_h8.cu) against the generic Mode A kernel,
// which still runs when per-block maxima are requested, and against exact math on sampled keys.
// Prints the time of both kernels. Usage: test_index_score_h8 [filter]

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

constexpr int kHeads = 8, kDim = 128, kPage = 16;

#define REQUIRE(cond)                                                                                  \
  do {                                                                                                 \
    if (!(cond)) {                                                                                     \
      std::printf("[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, onecat_last_error());          \
      std::exit(1);                                                                                    \
    }                                                                                                  \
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
  void put(const std::vector<T>& h, OnecatStream st) {
    REQUIRE(h.size() <= n);
    REQUIRE(onecat_memcpy_h2d_async(ptr, h.data(), h.size() * sizeof(T), st) == ONECAT_OK);
    REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
  }
  std::vector<T> get(OnecatStream st) const {
    std::vector<T> h(n);
    REQUIRE(onecat_memcpy_d2h_async(h.data(), ptr, n * sizeof(T), st) == ONECAT_OK);
    REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
    return h;
  }
};

uint16_t bits(__half h) {
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}
// Distance in FP16 steps.
int ulps(__half a, __half b) {
  auto ord = [](uint16_t u) { return (u & 0x8000u) ? -static_cast<int>(u & 0x7FFFu) : static_cast<int>(u); };
  return std::abs(ord(bits(a)) - ord(bits(b)));
}

struct Case {
  const char* name;
  int seqs, rows, keys;  // rows are dealt to the sequences in equal runs
  int first_pos;         // position of the first row of each run; negative counts from the end
  int dcp;
  int stride;            // 0: smallest that holds all owned keys
  bool odd_scales;       // some rows with zero or very small scales
};

bool run(OnecatSession sess, OnecatStream st, const Case& c) {
  std::mt19937 rng(7);
  const int blocks = (c.keys + kPage - 1) / kPage, vblocks = c.seqs * blocks;
  const int phys = (vblocks + c.dcp - 1) / c.dcp + 1;
  std::vector<int32_t> perm(vblocks), t2s(c.rows), pos(c.rows);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  const int run_rows = (c.rows + c.seqs - 1) / c.seqs;
  for (int r = 0; r < c.rows; ++r) {
    t2s[r] = r / run_rows;
    pos[r] = (c.first_pos < 0 ? c.keys + c.first_pos : c.first_pos) + r % run_rows;
  }
  std::uniform_int_distribution<int> i8(-127, 127);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::uniform_real_distribution<float> scale(0.008f, 0.04f);
  std::vector<int8_t> k(static_cast<size_t>(phys) * kPage * kDim);
  for (auto& x : k) x = static_cast<int8_t>(i8(rng));
  std::vector<float> ks(static_cast<size_t>(phys) * kPage * 2), w(static_cast<size_t>(c.rows) * kHeads);
  for (auto& x : ks) x = scale(rng);
  if (c.odd_scales) {
    for (size_t i = 0; i < ks.size(); i += 37) ks[i] = (i % 2) ? 0.0f : 3e-5f;
  }
  for (auto& x : w) x = 0.03f * gauss(rng);
  std::vector<__half> q(static_cast<size_t>(c.rows) * kHeads * kDim);
  for (auto& x : q) x = __float2half_rn(gauss(rng));

  Buf<int8_t> d_k(sess, k.size());
  Buf<float> d_ks(sess, ks.size()), d_w(sess, w.size());
  Buf<__half> d_q(sess, q.size());
  Buf<int32_t> d_bt(sess, perm.size()), d_t2s(sess, t2s.size()), d_pos(sess, pos.size());
  Buf<int32_t> d_olb(sess, vblocks), d_cnt(sess, c.seqs);
  d_k.put(k, st); d_ks.put(ks, st); d_w.put(w, st); d_q.put(q, st);
  d_bt.put(perm, st); d_t2s.put(t2s, st); d_pos.put(pos, st);

  bool ok = true;
  for (int rank = 0; rank < c.dcp; ++rank) {
    int owned = 0;
    for (int s = 0; s < c.seqs; ++s) {
      int n = 0;
      for (int b = 0; b < blocks; ++b) n += (perm[s * blocks + b] % c.dcp) == rank;
      owned = std::max(owned, n);
    }
    const int stride = c.stride > 0 ? c.stride : std::max(64, (owned * kPage + 63) / 64 * 64);
    const size_t cells = static_cast<size_t>(c.rows) * stride;
    Buf<__half> d_new(sess, cells), d_old(sess, cells), d_max(sess, cells / 8);
    d_new.put(std::vector<__half>(cells, __float2half_rn(12345.0f)), st);
    d_old.put(std::vector<__half>(cells, __float2half_rn(12345.0f)), st);

    OnecatMlaIndexInt8Desc d{};
    d.q_idx_fp16 = d_q.ptr; d.k_idx_cache_i8 = d_k.ptr; d.k_idx_scales_fp32 = d_ks.ptr;
    d.q_weights_fp32 = d_w.ptr; d.block_table = d_bt.ptr; d.token_to_seq = d_t2s.ptr; d.positions = d_pos.ptr;
    d.out_owned_lb = d_olb.ptr; d.out_owned_counts = d_cnt.ptr;
    d.num_seqs = c.seqs; d.num_rows = c.rows; d.idx_heads = kHeads; d.page_size_comp = kPage;
    d.max_blocks_per_seq = blocks; d.max_owned_blocks = blocks; d.ratio = 1; d.max_comp_len = c.keys;
    d.score_stride = stride; d.dcp_size = c.dcp; d.dcp_rank = rank;
    d.virtual_dummy_block = vblocks; d.phys_dummy_block = phys - 1;
    auto launch = [&](bool generic, bool reuse) {
      d.out_scores_fp16 = generic ? d_old.ptr : d_new.ptr;
      d.out_blk_max_fp16 = generic ? d_max.ptr : nullptr;
      d.q_is_ag_layout = reuse ? 0x10 : 0;
      REQUIRE(onecat_attn_mla_index_score_int8_dcp(sess, &d, st) == ONECAT_OK);
    };
    launch(false, false);
    launch(true, true);
    REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
    auto time_us = [&](bool generic) {
      const int reps = 60;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < reps; ++i) launch(generic, true);
      REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    const double us_new = time_us(false), us_old = time_us(true);

    const auto a = d_new.get(st), b = d_old.get(st);
    const auto cnt = d_cnt.get(st), olb = d_olb.get(st);
    size_t total = 0, differ = 0, far = 0, pattern = 0;
    int worst = 0;
    double err_max = 0.0, sq_new = 0.0, sq_old = 0.0;
    size_t sampled = 0, visible = 0;
    for (int32_t x : pos) visible += static_cast<size_t>(x + 1) / c.dcp;
    const size_t every = std::max<size_t>(1, visible / 4000);  // checked against exact math
    for (int r = 0; r < c.rows; ++r) {
      const int s = t2s[r], n = std::min(cnt[s] * kPage, stride);
      for (int col = 0; col < n; ++col) {
        const __half x = a[static_cast<size_t>(r) * stride + col], y = b[static_cast<size_t>(r) * stride + col];
        const int p = olb[static_cast<size_t>(s) * blocks + col / kPage] * kPage + col % kPage;
        const bool hidden = p > pos[r];
        if (hidden != (bits(x) == 0xFC00u) || hidden != (bits(y) == 0xFC00u)) { ++pattern; continue; }
        if (hidden) continue;
        ++total;
        const int u = ulps(x, y);
        differ += u != 0;
        // Near zero, positive and negative heads cancel and a step says nothing: use an absolute bound there.
        far += u > 2 && std::fabs(__half2float(x) - __half2float(y)) > 2e-3f;
        worst = std::max(worst, u);
        if (total % every == 0) {
          const size_t row = static_cast<size_t>(perm[s * blocks + p / kPage] / c.dcp) * kPage + p % kPage;
          double ref = 0.0, mass = 0.0;
          for (int h = 0; h < kHeads; ++h) {
            double dot = 0.0;
            for (int i = 0; i < kDim; ++i) {
              const double t = static_cast<double>(__half2float(q[(static_cast<size_t>(r) * kHeads + h) * kDim + i])) *
                               k[row * kDim + i] * ks[row * 2 + i / 64];
              dot += t;
              mass += std::fabs(t * w[r * kHeads + h]);
            }
            ref += std::max(dot, 0.0) * w[r * kHeads + h];
          }
          // Relative to the size of the summed products: the terms cancel, so the score itself can be near zero.
          const double e_new = (__half2float(x) - ref) / mass, e_old = (__half2float(y) - ref) / mass;
          err_max = std::max(err_max, std::fabs(e_new));
          sq_new += e_new * e_new;
          sq_old += e_old * e_old;
          ++sampled;
        }
      }
    }
    const double rms_new = std::sqrt(sq_new / std::max<size_t>(sampled, 1));
    const double rms_old = std::sqrt(sq_old / std::max<size_t>(sampled, 1));
    // 1000 samples or more: the RMS itself scatters by 1 to 2%.
    const bool good = pattern == 0 && far == 0 && sampled > 1000 && err_max < 5e-4 && rms_new <= 1.1 * rms_old;
    ok = ok && good;
    std::printf("[%s] %-26s rank %d keys/row %7d  not bit-equal %.4f%% (max %d steps, %zu far)  "
                "error vs exact: max %.1e, rms %.2e (generic %.2e)  wrong mask %zu  | new %7.1f us  generic %7.1f us  %.1fx\n",
                good ? "PASS" : "FAIL", c.name, rank, owned * kPage, 100.0 * differ / std::max<size_t>(total, 1),
                worst, far, err_max, rms_new, rms_old, pattern, us_new, us_old, us_old / us_new);
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string filter = argc > 1 ? argv[1] : "";
  OnecatSession sess = nullptr;
  OnecatStream st = nullptr;
  REQUIRE(onecat_session_create(0, &sess) == ONECAT_OK);
  REQUIRE(onecat_stream_create(sess, 0, &st) == ONECAT_OK);
  const Case cases[] = {
      {"one_token", 1, 1, 3000, -1, 1, 0, false},
      {"verify_4", 1, 4, 6700, -4, 2, 0, false},
      {"verify_3_small_scales", 1, 3, 3333, -3, 2, 0, true},
      {"mid_7", 1, 7, 5000, 2100, 2, 0, false},
      {"mid_11", 1, 11, 5000, 100, 1, 0, true},
      {"users_2x4", 2, 8, 6000, -4, 2, 0, false},
      {"users_3_uneven", 3, 7, 4100, -3, 2, 0, false},
      {"users_4x4_graph_stride", 4, 16, 9000, -4, 2, 131072, false},
      {"chunk_48", 1, 48, 9000, 4000, 2, 0, false},
      {"chunk_256", 1, 256, 13400, 9000, 2, 0, false},
      {"verify_4_at_200K", 1, 4, 200000, -4, 2, 262144, false},
      {"verify_4_at_500K", 1, 4, 500000, -4, 2, 524288, false},
      {"chunk_64_at_130K", 1, 64, 130000, -64, 2, 0, false},
      {"chunk_48_at_500K", 1, 48, 500000, -48, 2, 524288, false},
  };
  int failed = 0, ran = 0;
  for (const Case& c : cases) {
    if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) continue;
    ++ran;
    failed += run(sess, st, c) ? 0 : 1;
  }
  onecat_stream_destroy(st);
  onecat_session_destroy(sess);
  std::printf("%s: %d cases, %d failed\n", failed || !ran ? "[FAIL]" : "[PASS] test_index_score_h8", ran, failed);
  return failed || !ran ? 1 : 0;
}
