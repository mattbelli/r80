// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — CTest: token-sparse MQA with 32 query heads (dcp_token_sparse_mqa_h32.cu) against the
// generic kernel, which still serves outputs that are not 16-byte aligned, and against exact math on sampled
// tokens. Prints the time of both kernels. Usage: test_token_sparse_h32 [part of a case name]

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
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kHeads = 32, kDim = 256, kPage = 16;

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
    if (h.empty()) return;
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

struct Case {
  const char* name;
  int groups;  // rank groups of queries; each has 32 / groups heads
  int tokens, seqs, top_k, dcp;
  int len;     // keys per sequence
  bool dense;  // no list: every position up to the query
  float peak;  // scale of the scores: about 1 lets a few keys dominate, 0.05 makes all of them count
  bool holes;  // lists with empty, too large and future entries, and one token without any key
};

struct Result {
  std::vector<uint8_t> bytes;  // [group] slots of {FP16 out, FP32 lse}
  double us = 0.0;
};

// One rank's cache, queries and lists.
struct Data {
  std::vector<int8_t> k, v;
  std::vector<float> ks, vs;
  std::vector<__half> q;
  std::vector<int32_t> table, list, t2s, pos, lens;
};

Data make_data(const Case& c, int rank) {
  Data d;
  std::mt19937 rng(17);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  const int blocks = (c.len + kPage - 1) / kPage, vblocks = blocks * c.seqs;
  std::vector<int32_t> perm(vblocks);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  d.table = perm;
  const size_t rows = static_cast<size_t>((vblocks + c.dcp - 1) / c.dcp + 1) * kPage;
  std::vector<float> dir(kDim), noise(1 << 16);
  for (auto& x : dir) x = gauss(rng);
  for (auto& x : noise) x = gauss(rng);
  std::vector<int8_t> bytes(1 << 16);
  for (auto& x : bytes) x = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
  std::uniform_real_distribution<float> scale(0.004f, 0.02f);
  d.k.resize(rows * kDim);
  d.v.resize(rows * kDim);
  d.ks.resize(rows);
  d.vs.resize(rows);
  rng.seed(100 + rank);
  for (size_t r = 0; r < rows; ++r) {
    const float lean = 0.9f * noise[rng() & 0xFFFF];
    const size_t a = rng() % (noise.size() - kDim), b = rng() % (bytes.size() - kDim);
    for (int i = 0; i < kDim; ++i) {
      d.k[r * kDim + i] = static_cast<int8_t>(std::clamp(35.0f * (noise[a + i] + lean * dir[i]), -127.0f, 127.0f));
    }
    std::memcpy(&d.v[r * kDim], &bytes[b], kDim);
    d.ks[r] = 2.0f * scale(rng) * c.peak;
    d.vs[r] = c.holes && r % 7 < 2 ? ((r % 7) ? 3e-6f : 0.0f) : scale(rng);
  }
  rng.seed(5);
  d.lens.assign(c.seqs, 0);
  for (int s = 0; s < c.seqs; ++s) d.lens[s] = std::max(1, c.len - s * 37);
  const int run = (c.tokens + c.seqs - 1) / c.seqs;
  for (int t = 0; t < c.tokens; ++t) {
    d.t2s.push_back(t / run);
    d.pos.push_back(std::max(0, d.lens[t / run] - run + t % run));
  }
  d.q.resize(static_cast<size_t>(c.tokens) * kHeads * kDim);
  for (size_t i = 0; i < d.q.size(); i += kDim) {
    const size_t a = rng() % (noise.size() - kDim);
    for (int j = 0; j < kDim; ++j) d.q[i + j] = __float2half_rn(0.6f * noise[a + j] + 0.9f * dir[j]);
  }
  if (c.dense) return d;
  // Neighboring tokens share most of their picks, in ascending order, like the merged top-k lists.
  std::vector<int32_t> sel;
  std::vector<char> used;
  for (int t = 0; t < c.tokens; ++t) {
    const int len = d.lens[d.t2s[t]], want = std::min(c.top_k, len);
    if (t == 0 || d.t2s[t] != d.t2s[t - 1]) {
      sel.resize(len);
      std::iota(sel.begin(), sel.end(), 0);
      std::shuffle(sel.begin(), sel.end(), rng);
      sel.resize(want);
      used.assign(len, 0);
      for (int32_t p : sel) used[p] = 1;
    } else if (want < len) {
      for (int i = 0; i < want / 16; ++i) {
        int32_t& p = sel[rng() % sel.size()];
        used[p] = 0;
        do { p = static_cast<int32_t>(rng() % len); } while (used[p]);
        used[p] = 1;
      }
    }
    std::sort(sel.begin(), sel.end());
    const size_t at = d.list.size();
    d.list.resize(at + c.top_k, -1);
    std::copy(sel.begin(), sel.end(), d.list.begin() + at);
    if (c.holes) {
      for (int j = 0; j < c.top_k; ++j) {
        int32_t& p = d.list[at + j];
        if (t == 1 || j % 19 == 3) p = -1;
        else if (j % 37 == 5) p = len + 7;
        else if (j % 41 == 9) p = d.pos[t] + 1;
      }
    }
  }
  return d;
}

double now_us() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool run(OnecatSession sess, OnecatStream st, const Case& c, double* sum_old, double* sum_new) {
  const int heads = kHeads / c.groups;
  const int64_t out_bytes = static_cast<int64_t>(c.tokens) * heads * kDim * 2;
  const int64_t slot = (out_bytes + static_cast<int64_t>(c.tokens) * heads * 4 + 15) / 16 * 16;
  bool ok = true;
  for (int rank = 0; rank < (c.tokens >= 64 ? 1 : c.dcp); ++rank) {
    const Data h = make_data(c, rank);
    Buf<int8_t> k(sess, h.k.size()), v(sess, h.v.size());
    Buf<float> ks(sess, h.ks.size()), vs(sess, h.vs.size());
    Buf<__half> q(sess, h.q.size());
    Buf<int32_t> table(sess, h.table.size()), list(sess, h.list.size()), t2s(sess, h.t2s.size());
    Buf<int32_t> pos(sess, h.pos.size()), lens(sess, h.lens.size());
    Buf<uint8_t> out(sess, static_cast<size_t>(slot) * c.groups + 16), ws(sess, 8u << 20);
    k.put(h.k, st); v.put(h.v, st); ks.put(h.ks, st); vs.put(h.vs, st); q.put(h.q, st);
    table.put(h.table, st); list.put(h.list, st); t2s.put(h.t2s, st); pos.put(h.pos, st); lens.put(h.lens, st);

    OnecatDcpTokenSparseMqaDesc d{};
    d.q = q.ptr; d.k_cache = k.ptr; d.v_cache = v.ptr; d.k_scales = ks.ptr; d.v_scales = vs.ptr;
    d.block_table = table.ptr; d.topk_tokens = c.dense ? nullptr : list.ptr; d.token_to_seq = t2s.ptr;
    d.seq_lens = lens.ptr; d.query_positions = pos.ptr;
    d.workspace = ws.ptr; d.workspace_bytes = ws.n; d.peer_stride_bytes = slot;
    d.num_seqs = c.seqs; d.num_tokens = c.tokens; d.max_q_len = c.tokens; d.top_k = c.top_k;
    d.topk_stride = c.dense ? -1 : c.top_k;
    d.max_blocks_per_seq = static_cast<int32_t>(h.table.size()) / c.seqs;
    d.num_q_heads = heads; d.num_kv_heads = 1; d.head_dim = kDim; d.block_size = kPage;
    d.dcp_size = c.dcp; d.dcp_rank = rank; d.virtual_dummy_block = -1; d.phys_dummy_block = 0;
    d.q_is_ag_layout = c.groups > 1; d.softmax_scale = 1.0f / 16.0f;
    d.kv_codec = ONECAT_KV_INT8_PER_TOKEN_HEAD;

    auto measure = [&](int offset, int reps) {
      Result r;
      d.out_local = out.ptr + offset;
      d.lse_local = reinterpret_cast<float*>(out.ptr + offset + out_bytes);
      REQUIRE(onecat_memset_async(out.ptr, 0xAB, out.n, st) == ONECAT_OK);
      REQUIRE(onecat_attn_dcp_token_sparse_mqa(&d, st) == ONECAT_OK);
      REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
      const double t0 = now_us();
      for (int i = 0; i < reps; ++i) REQUIRE(onecat_attn_dcp_token_sparse_mqa(&d, st) == ONECAT_OK);
      REQUIRE(onecat_stream_sync(st) == ONECAT_OK);
      r.us = (now_us() - t0) / reps;
      const std::vector<uint8_t> all = out.get(st);
      r.bytes.assign(all.begin() + offset, all.begin() + offset + slot * c.groups);
      return r;
    };
    const Result old = measure(8, c.tokens >= 64 ? 3 : 50), cur = measure(0, c.tokens >= 64 ? 10 : 50);
    const Result again = measure(0, 1);
    const bool repeat = cur.bytes == again.bytes;
    // A long launch gives every token one CTA, so a token's result must not depend on the other tokens.
    bool alone = true;
    if (c.tokens > 256) {
      const int first = c.tokens;
      d.num_tokens = 200;
      if (c.groups == 1) {
        const Result part = measure(0, 1);
        for (int64_t i = 0; i < 200LL * heads * kDim * 2; ++i) alone = alone && part.bytes[i] == cur.bytes[i];
      }
      d.num_tokens = first;
    }

    // Exact math on up to 4 tokens.
    double err[2] = {0.0, 0.0}, lse_err[2] = {0.0, 0.0};
    const Result* res[2] = {&old, &cur};
    std::vector<int> sample = {0, 1, c.tokens / 2, c.tokens - 1};
    std::sort(sample.begin(), sample.end());
    sample.erase(std::unique(sample.begin(), sample.end()), sample.end());
    int most = 0;
    for (int t : sample) {
      if (t < 0 || t >= c.tokens) continue;
      const int s = h.t2s[t], limit = std::min(h.lens[s], h.pos[t] + 1);
      std::vector<size_t> rows;
      for (int j = 0; j < (c.dense ? std::min(c.top_k, limit) : c.top_k); ++j) {
        const int p = c.dense ? j : h.list[static_cast<size_t>(t) * c.top_k + j];
        if (p < 0 || p >= limit) continue;
        const int vb = h.table[static_cast<size_t>(s) * d.max_blocks_per_seq + p / kPage];
        if (vb % c.dcp == rank) rows.push_back(static_cast<size_t>(vb / c.dcp) * kPage + p % kPage);
      }
      most = std::max(most, static_cast<int>(rows.size()));
      for (int hd = 0; hd < kHeads; ++hd) {
        const int g = hd / heads, local = hd % heads;
        const __half* qr = &h.q[((static_cast<size_t>(g) * c.tokens + t) * heads + local) * kDim];
        std::vector<double> score(rows.size()), ref(kDim, 0.0);
        double m = -std::numeric_limits<double>::infinity(), l = 0.0, rms = 0.0;
        for (size_t i = 0; i < rows.size(); ++i) {
          double a = 0.0;
          for (int x = 0; x < kDim; ++x) a += static_cast<double>(__half2float(qr[x])) * h.k[rows[i] * kDim + x];
          score[i] = a * h.ks[rows[i]] / 16.0;
          m = std::max(m, score[i]);
        }
        for (size_t i = 0; i < rows.size(); ++i) {
          const double w = std::exp(score[i] - m);
          l += w;
          for (int x = 0; x < kDim; ++x) ref[x] += w * h.v[rows[i] * kDim + x] * static_cast<double>(h.vs[rows[i]]);
        }
        for (double& x : ref) {
          x = rows.empty() ? 0.0 : x / l;
          rms += x * x;
        }
        rms = std::max(std::sqrt(rms / kDim), 1e-4);
        for (int w = 0; w < 2; ++w) {
          const uint8_t* base = res[w]->bytes.data() + g * slot;
          const int64_t row = static_cast<int64_t>(t) * heads + local;
          for (int x = 0; x < kDim; ++x) {
            __half got;
            std::memcpy(&got, base + (row * kDim + x) * 2, 2);
            const double e = std::fabs(__half2float(got) - ref[x]) / rms;
            err[w] = std::isfinite(e) ? std::max(err[w], e) : 1e9;
          }
          float lse;
          std::memcpy(&lse, base + out_bytes + row * 4, 4);
          const double e = rows.empty() ? ((std::isinf(lse) && lse < 0.0f) ? 0.0 : 1e9) : std::fabs(lse - (m + std::log(l)));
          lse_err[w] = std::isfinite(e) ? std::max(lse_err[w], e) : 1e9;
        }
      }
    }
    // Largest difference between the two kernels over all outputs.
    double diff = 0.0, sum2 = 0.0;
    for (int g = 0; g < c.groups; ++g) {
      const __half* a = reinterpret_cast<const __half*>(old.bytes.data() + g * slot);
      const __half* b = reinterpret_cast<const __half*>(cur.bytes.data() + g * slot);
      for (int64_t i = 0; i < out_bytes / 2; ++i) {
        const double x = __half2float(a[i]), y = __half2float(b[i]);
        diff = std::isfinite(y - x) ? std::max(diff, std::fabs(y - x)) : 1e9;
        sum2 += x * x;
      }
    }
    diff /= std::max(std::sqrt(sum2 / (c.groups * out_bytes / 2)), 1e-4);
    const bool pass = repeat && alone && err[1] < std::max(4e-3, 1.5 * err[0]) && lse_err[1] < 1e-3 && diff < 0.05;
    ok = ok && pass;
    *sum_old += old.us;
    *sum_new += cur.us;
    std::printf("[%s] %-34s rank %d %5d keys  %9.1f -> %8.1f us (%5.2fx) | error vs exact %.1e -> %.1e, lse %.0e -> "
                "%.0e | kernels differ %.1e%s%s\n",
                pass ? " OK " : "FAIL", c.name, rank, most, old.us, cur.us, old.us / cur.us, err[0], err[1],
                lse_err[0], lse_err[1], diff, repeat ? "" : " | NOT REPEATABLE", alone ? "" : " | DEPENDS ON BATCH");
    std::fflush(stdout);
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const char* filter = argc > 1 ? argv[1] : "";
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
    std::printf("[SKIP] no CUDA device\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  OnecatStream st = nullptr;
  REQUIRE(onecat_session_create(0, &sess) == ONECAT_OK);
  REQUIRE(onecat_stream_create(sess, 0, &st) == ONECAT_OK);
  const Case cases[] = {
      // Two ranks, as served: 2 x 16 heads.
      {"two ranks, 3 tokens, holes", 2, 3, 1, 2048, 2, 9000, false, 1.0f, true},
      {"two ranks, 3 tokens, flat", 2, 3, 1, 2048, 2, 9000, false, 0.05f, false},
      {"two ranks, dense", 2, 40, 1, 2048, 2, 1700, true, 0.3f, false},
      {"two ranks, start of text", 2, 7, 1, 2048, 2, 7, true, 1.0f, false},
      {"two ranks, 3 sequences", 2, 6, 3, 300, 2, 700, false, 0.3f, false},
      {"four ranks, 4 x 8 heads", 4, 3, 1, 333, 4, 900, false, 1.0f, true},
      {"one rank, 32 heads", 1, 300, 1, 2048, 1, 5000, false, 0.3f, false},
      {"one rank, 17 keys", 1, 4, 1, 17, 1, 40, false, 1.0f, false},
      // Timing at the live sizes.
      {"decode, 4 tokens at 15K", 2, 4, 1, 2048, 2, 15000, false, 0.3f, false},
      {"decode, 4 tokens at 499K", 2, 4, 1, 2048, 2, 499000, false, 0.3f, false},
      {"decode, 8 tokens, 2 users", 2, 8, 2, 2048, 2, 60000, false, 0.3f, false},
      {"prefill 66 tokens at 15K", 2, 66, 1, 2048, 2, 15000, false, 0.3f, false},
      {"prefill 512 tokens at 15K", 2, 512, 1, 2048, 2, 15000, false, 0.3f, false},
      {"prefill 2048 tokens, dense", 2, 2048, 1, 2048, 2, 2048, true, 0.3f, false},
      {"prefill 2048 tokens at 15K", 2, 2048, 1, 2048, 2, 15000, false, 0.3f, false},
      {"prefill 2048 tokens at 120K", 2, 2048, 1, 2048, 2, 120000, false, 0.3f, false},
      {"prefill 2048 tokens at 499K", 2, 2048, 1, 2048, 2, 499000, false, 0.3f, false},
  };
  bool ok = true;
  int ran = 0;
  double sum_old = 0.0, sum_new = 0.0;
  for (const Case& c : cases) {
    if (std::strstr(c.name, filter) == nullptr) continue;
    ok = run(sess, st, c, &sum_old, &sum_new) && ok;
    ++ran;
  }
  onecat_stream_destroy(st);
  onecat_session_destroy(sess);
  std::printf("%s: %d cases, %.0f -> %.0f us in total\n", ok && ran > 0 ? "[PASS]" : "[FAIL]", ran, sum_old, sum_new);
  return ok && ran > 0 ? 0 : 1;
}
