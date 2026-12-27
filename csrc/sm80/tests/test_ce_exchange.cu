// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Two-card exchanges on the copy engines against the push kernels.
// The push kernels still carry every exchange that a graph records, so each case runs both ways and has to
// give the same bits, for gathers and all-to-alls the bits of the inputs. Then a random mix of large, small
// and recorded exchanges runs without any sync in between, while other work fills one card again and again:
// its blocks then run late and far apart, and stage positions that are reused too early give wrong data.
// Prints the speed of both. Usage: test_ce_exchange [part of a case name, or "mix"]
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

#define CHECK_OK(expr)                                                                   \
  do {                                                                                   \
    const OnecatStatus st_ = (expr);                                                     \
    if (st_ != ONECAT_OK) {                                                              \
      std::fprintf(stderr, "[FAIL] line %d: %s returned %d (%s)\n", __LINE__, #expr,     \
                   static_cast<int>(st_), onecat_last_error());                          \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

constexpr int kRanks = 2;
constexpr size_t kMiB = size_t{1} << 20;

// Holds half an SM per block for `cycles`.
__global__ __launch_bounds__(1024, 2) void busy_kernel(unsigned int* started, long long cycles) {
  const long long t0 = clock64();
  if (threadIdx.x == 0) atomicAdd(started, 1u);
  while (clock64() - t0 < cycles) {
  }
}

__global__ void wait_started_kernel(const volatile unsigned int* started, unsigned int target) {
  if (threadIdx.x == 0) {
    while (*started < target) {
    }
  }
}

// Adds a hash of all words and their positions to `*sum`.
__global__ __launch_bounds__(256, 4) void fingerprint_kernel(const unsigned long long* __restrict__ data,
                                                             size_t n, unsigned long long* __restrict__ sum) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  unsigned long long h = 0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    unsigned long long x = (data[i] ^ (i * 0x9E3779B97F4A7C15ull)) * 0xFF51AFD7ED558CCDull;
    h += x ^ (x >> 33);
  }
  atomicAdd(sum, h);
}

enum class Op { Gather, GatherInPlace, AllToAll, WideRes, WideResTwoReads, Norm, NormResidual };

struct Case {
  Op op;
  int tokens;  // gather and all-to-all: slice size in 16-byte units
  int hidden;
  bool moves_only() const { return op == Op::Gather || op == Op::GatherInPlace || op == Op::AllToAll; }
  bool wide() const { return op == Op::WideRes || op == Op::WideResTwoReads; }
  size_t bytes() const {  // buffers A and B that the case touches, C three times as much for `wide`
    const size_t n = static_cast<size_t>(tokens);
    return moves_only() ? 2 * n * 16 : n * hidden * 2;
  }
  size_t sent_bytes() const {  // over the link, per direction
    if (moves_only()) return bytes() / 2;
    return op == Op::WideResTwoReads ? bytes() * 3 / 2 : bytes();
  }
  std::string name() const {
    static const char* kNames[] = {"all-gather", "all-gather in place", "all-to-all", "wide residual, 1 read",
                                   "wide residual, 2 reads", "norm", "norm + residual"};
    char s[96];
    std::snprintf(s, sizeof s, "%s %d x %d", kNames[static_cast<int>(op)], tokens, hidden);
    return s;
  }
};

struct Rank {
  OnecatSession sess = nullptr;
  OnecatComm comm = nullptr;
  OnecatGraphCache graphs = nullptr;
  OnecatStream st = nullptr, busy = nullptr;  // exchanges; work that fills the card
  OnecatEvent here = nullptr;
  int sms = 0;
  unsigned int* started = nullptr;  // blocks of `busy_kernel` so far
  unsigned int launched = 0;
  std::vector<uint16_t> host_in;
  char *in = nullptr, *a = nullptr, *b = nullptr, *c = nullptr;  // inputs; outputs and in-place buffers
  float* logits = nullptr;
  char* norm = nullptr;
  size_t cap = 0;
};

cudaStream_t raw(OnecatStream s) { return reinterpret_cast<const OnecatStreamImpl*>(s)->stream; }

// FP16 bits of a value in [-2, 2).
uint16_t random_half(std::mt19937& rng) {
  const uint32_t r = rng();
  return static_cast<uint16_t>(((r & 1u) << 15) | ((8u + ((r >> 1) & 7u)) << 10) | ((r >> 8) & 0x3FFu));
}

bool setup(Rank& r, int rank, size_t cap) {
  CHECK_OK(onecat_session_bind_thread(r.sess));
  r.cap = cap;
  std::mt19937 rng(11u + static_cast<uint32_t>(rank)), shared(5u);
  std::vector<uint16_t> norm(8192);
  r.host_in.resize(cap / 2);
  for (auto& v : r.host_in) v = random_half(rng);
  for (auto& v : norm) v = random_half(shared);
  const float logits[12] = {0.3f, -0.4f, 0.1f, 0.7f, -0.2f, 0.5f, -0.6f, 0.2f, 0.9f, 0.4f, -0.1f, 0.8f};
  void* p[7] = {};
  const size_t sizes[7] = {cap, cap, cap, 3 * cap, norm.size() * 2, sizeof logits, sizeof(unsigned int)};
  for (int i = 0; i < 7; ++i) CHECK_OK(onecat_vram_alloc(r.sess, sizes[i], &p[i]));
  r.in = static_cast<char*>(p[0]); r.a = static_cast<char*>(p[1]); r.b = static_cast<char*>(p[2]);
  r.c = static_cast<char*>(p[3]); r.norm = static_cast<char*>(p[4]); r.logits = static_cast<float*>(p[5]);
  r.started = static_cast<unsigned int*>(p[6]);
  CHECK_OK(onecat_stream_create(r.sess, 0, &r.busy));
  CHECK_OK(onecat_event_create(r.sess, false, &r.here));
  if (cudaDeviceGetAttribute(&r.sms, cudaDevAttrMultiProcessorCount, rank) != cudaSuccess) return false;
  CHECK_OK(onecat_memset_async(r.started, 0, sizeof(unsigned int), r.st));
  CHECK_OK(onecat_memcpy_h2d_async(r.in, r.host_in.data(), cap, r.st));
  CHECK_OK(onecat_memcpy_h2d_async(r.norm, norm.data(), norm.size() * 2, r.st));
  CHECK_OK(onecat_memcpy_h2d_async(r.logits, logits, sizeof logits, r.st));
  CHECK_OK(onecat_stream_sync(r.st));
  return true;
}

// Puts the start values of the case into its buffers. The residual streams start equal on both ranks only
// where that matters: each rank reads and writes its own rows.
bool prepare(Rank& r, const Case& c, size_t shift) {
  const size_t n = c.bytes();
  CHECK_OK(onecat_memcpy_d2d_async(r.a, r.in + shift, n, r.st));
  CHECK_OK(onecat_memset_async(r.b, 0x11, n, r.st));
  if (c.wide()) {
    for (int s = 0; s < 3; ++s) CHECK_OK(onecat_memcpy_d2d_async(r.c + s * n, r.in + shift, n, r.st));
  } else {
    CHECK_OK(onecat_memcpy_d2d_async(r.c, r.in + shift, n, r.st));
  }
  return true;
}

bool launch(Rank& r, int rank, const Case& c, size_t shift) {
  const char* in = r.in + shift;
  const size_t n = c.bytes(), slice = n / 2;
  switch (c.op) {
    case Op::Gather:
      CHECK_OK(onecat_comm_all_gather(r.comm, in, r.a, slice / 2, ONECAT_DTYPE_FP16, r.st));
      break;
    case Op::GatherInPlace:
      CHECK_OK(onecat_comm_all_gather(r.comm, r.a + rank * slice, r.a, slice / 2, ONECAT_DTYPE_FP16, r.st));
      break;
    case Op::AllToAll:
      CHECK_OK(onecat_comm_all_to_all(r.comm, in, r.a, slice / 2, ONECAT_DTYPE_FP16, r.st));
      break;
    case Op::WideRes:
    case Op::WideResTwoReads: {
      OnecatCommWideResDesc d{};
      d.streams_in = d.streams_out = r.c;
      d.update_partial = in;
      d.write_logit = r.logits;
      d.retention_logit = r.logits + 3;
      d.read_logit1 = r.logits + 6;
      d.norm_weight1 = r.norm;
      d.out1 = r.a;
      if (c.op == Op::WideResTwoReads) {
        d.read_logit2 = r.logits + 9;
        d.norm_weight2 = r.norm;
        d.out2 = r.b;
      }
      d.num_tokens = c.tokens;
      d.num_streams = 3;
      d.hidden_size = c.hidden;
      d.max_forget = 0.5f;
      d.eps1 = d.eps2 = 1e-5f;
      CHECK_OK(onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(r.comm, &d, r.st));
      break;
    }
    case Op::Norm:
    case Op::NormResidual: {
      OnecatCommRmsNormDesc d{};
      d.hidden_inout = r.a;
      d.residual_inout = c.op == Op::NormResidual ? r.c : nullptr;
      d.norm_weight = r.norm;
      d.num_tokens = c.tokens;
      d.hidden_size = c.hidden;
      d.eps = 1e-5f;
      CHECK_OK(onecat_comm_prefill_push_rs_rms_norm_ag_fp16(r.comm, &d, r.st));
      break;
    }
  }
  return true;
}

// All buffers a case writes, on the host.
bool fetch(Rank& r, const Case& c, std::vector<char>* out) {
  const size_t n = c.bytes();
  out->resize(2 * n + (c.wide() ? 3 * n : n));
  CHECK_OK(onecat_memcpy_d2h_async(out->data(), r.a, n, r.st));
  CHECK_OK(onecat_memcpy_d2h_async(out->data() + n, r.b, n, r.st));
  CHECK_OK(onecat_memcpy_d2h_async(out->data() + 2 * n, r.c, out->size() - 2 * n, r.st));
  CHECK_OK(onecat_stream_sync(r.st));
  return true;
}

// Runs `body` for both ranks on their own threads, as the engine does.
bool on_ranks(Rank (&ranks)[kRanks], const std::function<bool(Rank&, int)>& body) {
  bool ok[kRanks] = {};
  std::vector<std::thread> threads;
  for (int i = 0; i < kRanks; ++i) {
    threads.emplace_back([&, i] {
      ok[i] = onecat_session_bind_thread(ranks[i].sess) == ONECAT_OK && body(ranks[i], i);
    });
  }
  for (auto& t : threads) t.join();
  return ok[0] && ok[1];
}

uint64_t g_key = 0;

bool push_kernels(Rank& r, int rank, const Case& c, size_t shift, uint64_t key) {
  CHECK_OK(onecat_graph_begin_capture(r.graphs, r.st));
  const bool ok = launch(r, rank, c, shift);
  CHECK_OK(onecat_graph_end_capture(r.graphs, key, r.st));
  return ok;
}

// From this point of the main stream on, all but half an SM of the card is busy for `cycles`.
bool fill_card(Rank& r, long long cycles) {
  CHECK_OK(onecat_event_record(r.here, r.st));
  CHECK_OK(onecat_stream_wait_event(r.busy, r.here));
  const int blocks = 2 * r.sms - 1;
  busy_kernel<<<blocks, 1024, 0, raw(r.busy)>>>(r.started, cycles);
  r.launched += static_cast<unsigned int>(blocks);
  wait_started_kernel<<<1, 32, 0, raw(r.st)>>>(r.started, r.launched);
  return cudaGetLastError() == cudaSuccess;
}

// Hashes of the three buffers of a case, added to `sums[0..3)` on the main stream.
bool fingerprint(Rank& r, const Case& c, unsigned long long* sums) {
  const char* parts[3] = {r.a, r.b, r.c};
  for (int p = 0; p < 3; ++p) {
    const size_t n = c.bytes() * (p == 2 && c.wide() ? 3 : 1);
    fingerprint_kernel<<<128, 256, 0, raw(r.st)>>>(reinterpret_cast<const unsigned long long*>(parts[p]), n / 8,
                                                   sums + p);
  }
  return cudaGetLastError() == cudaSuccess;
}

// Buffer A of `rank` after a gather or an all-to-all, checked against the inputs of both ranks.
bool moved_right(const Rank (&ranks)[kRanks], const Case& c, int rank, const std::vector<char>& a) {
  const size_t slice = c.bytes() / 2;
  for (int p = 0; p < kRanks; ++p) {
    const int sent = c.op == Op::AllToAll ? rank : (c.op == Op::GatherInPlace ? p : 0);  // slice of p's input
    const char* want = reinterpret_cast<const char*>(ranks[p].host_in.data()) + sent * slice;
    if (std::memcmp(a.data() + p * slice, want, slice) != 0) return false;
  }
  return true;
}

// Largest distance between two FP16 buffers, in FP16 steps.
int fp16_steps(const std::vector<char>& x, const std::vector<char>& y) {
  int worst = 0;
  for (size_t k = 0; k + 1 < x.size(); k += 2) {
    uint16_t u, v;
    std::memcpy(&u, x.data() + k, 2);
    std::memcpy(&v, y.data() + k, 2);
    const int a = (u & 0x8000u) ? -(u & 0x7FFF) : u, b = (v & 0x8000u) ? -(v & 0x7FFF) : v;
    worst = std::max(worst, std::abs(a - b));
  }
  return worst;
}

bool run_case(Rank (&ranks)[kRanks], const Case& c) {
  // Rows of 5120 have a push kernel of their own that adds the squares in another order.
  const int allowed_steps = c.hidden == 5120 ? 1 : 0;
  std::vector<char> want[kRanks], got[kRanks];
  double us[2][kRanks] = {};
  const uint64_t key = ++g_key;
  const int reps = static_cast<int>(std::clamp<size_t>(400 * kMiB / c.sent_bytes(), 8, 100));
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    if (!push_kernels(r, i, c, 0, key) || !prepare(r, c, 0)) return false;
    CHECK_OK(onecat_graph_launch(r.graphs, key, r.st));
    if (!fetch(r, c, &want[i]) || !prepare(r, c, 0) || !launch(r, i, c, 0) || !fetch(r, c, &got[i])) return false;
    for (int kind = 0; kind < 2; ++kind) {
      CHECK_OK(onecat_comm_barrier(r.comm, r.st));
      CHECK_OK(onecat_stream_sync(r.st));
      const auto t0 = std::chrono::steady_clock::now();
      for (int k = 0; k < reps; ++k) {
        if (kind == 0) CHECK_OK(onecat_graph_launch(r.graphs, key, r.st));
        else if (!launch(r, i, c, 0)) return false;
      }
      CHECK_OK(onecat_stream_sync(r.st));
      us[kind][i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    }
    return true;
  });
  if (!ok) return false;
  bool same = true, push_right = true, ce_right = true;
  size_t changed = 0;
  for (int i = 0; i < kRanks; ++i) {
    same = same && (want[i] == got[i] || fp16_steps(want[i], got[i]) <= allowed_steps);
    if (c.moves_only()) {
      push_right = push_right && moved_right(ranks, c, i, want[i]);
      ce_right = ce_right && moved_right(ranks, c, i, got[i]);
    }
    for (size_t k = 0; k < c.bytes(); k += 64) changed += static_cast<unsigned char>(want[i][k]) != 0x11;
  }
  const size_t n = c.bytes();
  const bool agree = std::memcmp(want[0].data(), want[1].data(), n) == 0 || c.op == Op::AllToAll;
  const bool good = same && agree && changed && push_right && ce_right;
  const double push = std::max(us[0][0], us[0][1]), ce = std::max(us[1][0], us[1][1]);
  std::printf("[%s] %-36s %6.2f MB each way | push kernels %7.1f us %5.1f GB/s | now %7.1f us %5.1f GB/s | %.2fx\n",
              good ? "PASS" : "FAIL", c.name().c_str(), c.sent_bytes() / 1e6, push,
              c.sent_bytes() / push / 1e3, ce, c.sent_bytes() / ce / 1e3, push / ce);
  if (!same) std::printf("       the two ways differ\n");
  if (!agree) std::printf("       push kernels: the ranks disagree\n");
  if (!push_right) std::printf("       push kernels: not the data that was sent\n");
  if (!ce_right) std::printf("       now: not the data that was sent\n");
  return good;
}

// Many exchanges back to back: large ones on the copy engines between small and recorded ones on the push
// kernels, which use the same stage slots, with one card full every few steps. Compares all output bytes with
// those of a slow run.
bool run_mix(Rank (&ranks)[kRanks], const std::vector<Case>& cases, int count, uint32_t seed) {
  struct Step { Case c; size_t shift; bool recorded; int full_card; long long cycles; uint64_t key; };
  std::mt19937 rng(seed);
  std::vector<Step> steps;
  for (int k = 0; k < count; ++k) {
    const Case c = cases[rng() % cases.size()];
    const size_t shift = (rng() % 64) * 4096;
    const bool recorded = rng() % 3 == 0;
    const int full_card = static_cast<int>(rng() % 5);  // neither for 2 to 4
    steps.push_back({c, shift, recorded, full_card, 300000 + static_cast<long long>(rng() % 4000000), ++g_key});
  }
  std::vector<unsigned long long> want[kRanks], got[kRanks];
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    for (const Step& s : steps) {
      if (!push_kernels(r, i, s.c, s.shift, s.key)) return false;
    }
    const size_t bytes = 3 * steps.size() * sizeof(unsigned long long);
    void* sums = nullptr;
    CHECK_OK(onecat_vram_alloc(r.sess, bytes, &sums));
    for (int pass = 0; pass < 2; ++pass) {  // 0: push kernels, one at a time; 1: as fast as they launch
      CHECK_OK(onecat_memset_async(sums, 0, bytes, r.st));
      for (size_t k = 0; k < steps.size(); ++k) {
        const Step& s = steps[k];
        if (!prepare(r, s.c, s.shift)) return false;
        if (pass == 1 && s.full_card == i && !fill_card(r, s.cycles)) return false;
        if (pass == 0 || s.recorded) CHECK_OK(onecat_graph_launch(r.graphs, s.key, r.st));
        else if (!launch(r, i, s.c, s.shift)) return false;
        if (!fingerprint(r, s.c, static_cast<unsigned long long*>(sums) + 3 * k)) return false;
        if (pass == 0) CHECK_OK(onecat_stream_sync(r.st));
      }
      auto& out = pass == 0 ? want[i] : got[i];
      out.resize(3 * steps.size());
      CHECK_OK(onecat_memcpy_d2h_async(out.data(), sums, bytes, r.st));
      CHECK_OK(onecat_stream_sync(r.st));
    }
    onecat_vram_free(r.sess, sums);
    return true;
  });
  if (!ok) return false;
  int wrong = 0;
  for (size_t k = 0; k < 3 * steps.size(); ++k) {
    for (int i = 0; i < kRanks; ++i) {
      if (want[i][k] == got[i][k] || ++wrong > 3) continue;
      const Step& s = steps[k / 3];
      std::printf("       step %zu (%s, %s): buffer %c of rank %d is wrong\n", k / 3, s.c.name().c_str(),
                  s.recorded ? "recorded" : "launched", "ABC"[k % 3], i);
    }
  }
  return wrong == 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string filter = argc > 1 ? argv[1] : "";
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices < kRanks) {
    std::printf("[SKIP] needs %d GPUs, found %d\n", kRanks, devices);
    return 0;
  }
  Rank ranks[kRanks];
  OnecatSession sessions[kRanks];
  OnecatComm comms[kRanks];
  bool ok = true;
  for (int i = 0; i < kRanks && ok; ++i) {
    ok = onecat_session_create(i, &ranks[i].sess) == ONECAT_OK;
    sessions[i] = ranks[i].sess;
  }
  ok = ok && onecat_comm_create_local_p2p(sessions, kRanks, comms) == ONECAT_OK;
  if (ok && !onecat_comm_has_nvlink_p2p(comms[0])) {
    std::printf("[SKIP] no peer access between the two GPUs\n");
    return 0;
  }
  for (int i = 0; i < kRanks && ok; ++i) {
    ranks[i].comm = comms[i];
    ranks[i].st = onecat_session_compute_stream(ranks[i].sess);
    ok = onecat_session_bind_thread(ranks[i].sess) == ONECAT_OK &&
         onecat_graph_cache_create(ranks[i].sess, &ranks[i].graphs) == ONECAT_OK && setup(ranks[i], i, 160 * kMiB);
  }
  if (!ok) std::fprintf(stderr, "[FAIL] setup: %s\n", onecat_last_error());

  const std::vector<Case> cases = {
      {Op::WideRes, 66, 5632},          {Op::WideRes, 96, 5632},           {Op::WideRes, 128, 5632},
      {Op::WideResTwoReads, 66, 5632},  {Op::WideResTwoReads, 128, 5632},  {Op::Norm, 180, 1536},
      {Op::Norm, 400, 1536},            {Op::AllToAll, 17000, 1},          {Op::AllToAll, 34000, 1},
      {Op::WideRes, 200, 5632},         {Op::WideRes, 512, 5632},          {Op::WideRes, 2048, 5632},
      {Op::WideRes, 2978, 5632},        {Op::WideRes, 4096, 5632},         {Op::WideResTwoReads, 200, 5632},
      {Op::WideResTwoReads, 2048, 5632}, {Op::WideResTwoReads, 4096, 5632}, {Op::WideResTwoReads, 1346, 5632},
      {Op::Norm, 700, 1536},            {Op::Norm, 2048, 1536},            {Op::Norm, 4096, 1536},
      {Op::NormResidual, 2048, 1536},   {Op::NormResidual, 2048, 5120},    {Op::NormResidual, 6000, 4096},
      {Op::Gather, 65536, 1},           {Op::Gather, 98304, 1},            {Op::Gather, 196608, 1},
      {Op::Gather, 1048576, 1},         {Op::Gather, 1048577, 1},          {Op::Gather, 2097152, 1},
      {Op::Gather, 1350000, 1},         {Op::Gather, 4500000, 1},          {Op::GatherInPlace, 1048576, 1},
      {Op::AllToAll, 65536, 1},         {Op::AllToAll, 1056768, 1},        {Op::AllToAll, 2113536, 1},
      {Op::AllToAll, 1350000, 1},
  };
  int ran = 0, failed = 0;
  for (const Case& c : cases) {
    if (!ok) break;
    if (!filter.empty() && c.name().find(filter) == std::string::npos) continue;
    ++ran;
    failed += run_case(ranks, c) ? 0 : 1;
  }
  // 1,350,000 x 16 bytes and 4,096 rows with two reads leave a short last chunk to the push kernels.
  const std::vector<Case> mix = {
      {Op::WideRes, 2048, 5632},       {Op::WideResTwoReads, 2048, 5632}, {Op::WideResTwoReads, 4096, 5632},
      {Op::WideResTwoReads, 400, 5632}, {Op::WideRes, 128, 5632},         {Op::Norm, 2048, 1536},
      {Op::Norm, 200, 1536},           {Op::Gather, 1048576, 1},          {Op::Gather, 1350000, 1},
      {Op::Gather, 20000, 1},          {Op::Gather, 500, 1},              {Op::AllToAll, 1056768, 1},
      {Op::AllToAll, 1350000, 1},      {Op::AllToAll, 30000, 1},          {Op::WideRes, 40, 5632},
  };
  for (uint32_t seed = 1; ok && seed <= 4; ++seed) {
    const std::string name = "mix " + std::to_string(seed);
    if (name.find(filter) == std::string::npos) continue;
    ++ran;
    const bool good = run_mix(ranks, mix, 150, seed);
    failed += good ? 0 : 1;
    std::printf("[%s] %s: 150 exchanges back to back\n", good ? "PASS" : "FAIL", name.c_str());
  }
  std::printf("%s: %d cases, %d failed\n", ok && ran && !failed ? "[PASS] test_ce_exchange" : "[FAIL]", ran, failed);
  return ok && ran && !failed ? 0 : 1;
}
