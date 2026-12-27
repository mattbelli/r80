// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The data of one of three cards for all of them, handed on from card to card.
//
// Calls of all sizes and roots follow each other without a sync, some of them recorded in graphs and with barriers and short broadcasts of
// the older kind in between, which share the slots and the counter. The words behind the data must stay as they were.
// Usage: test_chain_broadcast [rounds of the speed test]
#include "onecat/comm.h"
#include "onecat/runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <thread>
#include <vector>

namespace {

#define CHECK_OK(expr)                                                                                                        \
  do {                                                                                                                        \
    const OnecatStatus st_ = (expr);                                                                                          \
    if (st_ != ONECAT_OK) {                                                                                                   \
      std::fprintf(stderr, "[FAIL] line %d: %s returned %d (%s)\n", __LINE__, #expr, static_cast<int>(st_), onecat_last_error()); \
      return false;                                                                                                           \
    }                                                                                                                         \
  } while (0)

constexpr int kRanks = 3;
constexpr size_t kBehind = 8;  // words behind the data
constexpr uint32_t kUntouched = 0xABCD1234u;

struct Rank {
  OnecatSession sess = nullptr;
  OnecatComm comm = nullptr;
  OnecatGraphCache graphs = nullptr;
  OnecatStream st = nullptr;
};

struct Case {
  size_t bytes;
  int root;
  bool recorded;
};

bool on_ranks(std::vector<Rank>& ranks, const std::function<bool(Rank&, int)>& body) {
  std::vector<char> ok(ranks.size());
  std::vector<std::thread> threads;
  for (size_t i = 0; i < ranks.size(); ++i) {
    threads.emplace_back([&, i] { ok[i] = onecat_session_bind_thread(ranks[i].sess) == ONECAT_OK && body(ranks[i], static_cast<int>(i)); });
  }
  for (auto& t : threads) t.join();
  return std::all_of(ok.begin(), ok.end(), [](char c) { return c != 0; });
}

// What a rank has before: only the root's words are wanted.
std::vector<uint32_t> words_of(const Case& c, size_t k, int rank) {
  std::vector<uint32_t> v(c.bytes / 4 + kBehind, kUntouched);
  std::minstd_rand rng(static_cast<uint32_t>(k * 7 + static_cast<size_t>(rank) + 1));
  for (size_t i = 0; i < c.bytes / 4; ++i) v[i] = i % 5 == 0 ? 0xFFFFFFFFu : static_cast<uint32_t>(rng());
  return v;
}

bool run(std::vector<Rank>& ranks, const std::vector<Case>& cases, const char* name) {
  static uint64_t key = 0;
  const uint64_t first_key = key;
  key += cases.size();
  std::vector<size_t> wrong(ranks.size());
  const bool ok = on_ranks(ranks, [&](Rank& r, int self) {
    std::vector<void*> at(cases.size());
    std::vector<std::vector<uint32_t>> got(cases.size());
    void* shortly = nullptr;
    CHECK_OK(onecat_vram_alloc(r.sess, 256, &shortly));
    for (size_t k = 0; k < cases.size(); ++k) {
      got[k] = words_of(cases[k], k, self);
      CHECK_OK(onecat_vram_alloc(r.sess, got[k].size() * 4, &at[k]));
      CHECK_OK(onecat_memcpy_h2d_async(at[k], got[k].data(), got[k].size() * 4, r.st));
    }
    CHECK_OK(onecat_stream_sync(r.st));
    for (size_t k = 0; k < cases.size(); ++k) {
      const Case& c = cases[k];
      auto send = [&] { return onecat_comm_broadcast(r.comm, at[k], c.bytes, c.root, r.st); };
      if (c.recorded) {
        CHECK_OK(onecat_graph_begin_capture(r.graphs, r.st));
        const OnecatStatus st = send();
        CHECK_OK(onecat_graph_end_capture(r.graphs, first_key + k, r.st));
        CHECK_OK(st);
        CHECK_OK(onecat_graph_launch(r.graphs, first_key + k, r.st));
      } else {
        CHECK_OK(send());
      }
      if (k % 3 == 1) CHECK_OK(onecat_comm_barrier(r.comm, r.st));
      if (k % 4 == 2) CHECK_OK(onecat_comm_broadcast(r.comm, shortly, 256, static_cast<int32_t>(k % kRanks), r.st));
    }
    for (size_t k = 0; k < cases.size(); ++k) CHECK_OK(onecat_memcpy_d2h_async(got[k].data(), at[k], got[k].size() * 4, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    for (size_t k = 0; k < cases.size(); ++k) {
      const std::vector<uint32_t> want = words_of(cases[k], k, cases[k].root);
      for (size_t i = 0; i < want.size(); ++i) wrong[self] += got[k][i] != want[i];
      onecat_vram_free(r.sess, at[k]);
    }
    onecat_vram_free(r.sess, shortly);
    return true;
  });
  const size_t all_wrong = wrong[0] + wrong[1] + wrong[2];
  std::printf("[%s] %s: %zu broadcasts, %zu wrong words\n", ok && all_wrong == 0 ? "PASS" : "FAIL", name, cases.size(), all_wrong);
  return ok && all_wrong == 0;
}

bool speed(std::vector<Rank>& ranks, size_t bytes, int rounds) {
  std::vector<double> us(ranks.size());
  const bool ok = on_ranks(ranks, [&](Rank& r, int self) {
    void* at = nullptr;
    CHECK_OK(onecat_vram_alloc(r.sess, bytes, &at));
    CHECK_OK(onecat_memset_async(at, self, bytes, r.st));
    CHECK_OK(onecat_comm_barrier(r.comm, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < rounds; ++k) CHECK_OK(onecat_comm_broadcast(r.comm, at, bytes, 0, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    us[self] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / rounds;
    onecat_vram_free(r.sess, at);
    return true;
  });
  const double most = *std::max_element(us.begin(), us.end());
  std::printf("       %8zu bytes from rank 0, %s: %8.1f us, %.2f GB/s\n", bytes, bytes % 16 == 0 ? "in a chain" : "into both", most,
              static_cast<double>(bytes) / most / 1000.0);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices < kRanks) {
    std::printf("[SKIP] needs %d GPUs, found %d\n", kRanks, devices);
    return 0;
  }
  std::vector<Rank> ranks(kRanks);
  OnecatSession sessions[kRanks];
  OnecatComm comms[kRanks];
  bool ok = true;
  for (int i = 0; i < kRanks && ok; ++i) {
    ok = onecat_session_create(i, &ranks[i].sess) == ONECAT_OK;
    sessions[i] = ranks[i].sess;
  }
  ok = ok && onecat_comm_create_local_p2p(sessions, kRanks, comms) == ONECAT_OK;
  for (int i = 0; i < kRanks && ok; ++i) {
    ranks[i].comm = comms[i];
    ranks[i].st = onecat_session_compute_stream(ranks[i].sess);
    ok = onecat_session_bind_thread(ranks[i].sess) == ONECAT_OK && onecat_graph_cache_create(ranks[i].sess, &ranks[i].graphs) == ONECAT_OK;
  }
  if (!ok) {
    std::fprintf(stderr, "[FAIL] setup: %s\n", onecat_last_error());
    return 1;
  }
  constexpr size_t kMiB = size_t{1} << 20;
  std::vector<Case> sizes, mix;
  for (const size_t bytes : {size_t{4096}, size_t{4112}, size_t{24576}, size_t{98304}, kMiB - 16, kMiB, kMiB + 16, 3 * kMiB, 18 * kMiB + 48}) {
    for (int root = 0; root < kRanks; ++root) sizes.push_back({bytes, root, false});
  }
  std::minstd_rand rng(5);
  for (int k = 0; k < 40; ++k) mix.push_back({(rng() % (k % 5 == 0 ? 200000 : 9000) + 1) * 16, static_cast<int>(rng() % kRanks), k % 3 == 0});
  ok = run(ranks, sizes, "all sizes from every root");
  ok = run(ranks, mix, "a mix, some of them recorded") && ok;
  if (const int rounds = argc > 1 ? std::atoi(argv[1]) : 0; rounds > 0) {
    // Four bytes more take the other way: the root stores into both cards at the same time.
    for (const size_t bytes : {size_t{24576}, size_t{98304}, size_t{393216}, size_t{2048 * 12288}}) {
      const int turns = std::max(bytes > kMiB ? rounds / 20 : rounds, 1);
      ok = speed(ranks, bytes, turns) && speed(ranks, bytes + 4, turns) && ok;
    }
  }
  std::printf("%s\n", ok ? "all passed" : "FAILED");
  std::fflush(stdout);
  std::_Exit(ok ? 0 : 1);
}
