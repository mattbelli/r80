// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Every rank has filled its share of some rows of positions; afterwards all ranks have all rows.
//
// Many gathers follow each other without a sync, each into its own memory, so a slot that is used again too early shows. For two ranks
// some of them are recorded in graphs. The rows behind the last one must stay as they were.
// Usage: test_gather_positions [rounds of the speed test] [ranks, else two and three]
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

constexpr int kMostRanks = 3;
constexpr int32_t kUntouched = -77;

struct Rank {
  OnecatSession sess = nullptr;
  OnecatComm comm = nullptr;
  OnecatGraphCache graphs = nullptr;
  OnecatStream st = nullptr;
};

struct Case {
  int rows, per_row;
  bool recorded;
  std::vector<int32_t> want;  // all rows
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

Case make_case(int rows, int per_row, bool recorded, std::mt19937& rng) {
  Case c{rows, per_row, recorded, std::vector<int32_t>(static_cast<size_t>(rows) * per_row)};
  for (auto& v : c.want) v = rng() % 97u == 0u ? -1 : static_cast<int32_t>(rng() % 0xFFFFFu);
  for (size_t k = 0; k < c.want.size(); k += 1009) c.want[k] = k % 2 == 0 ? 0 : 0xFFFFE;  // the ends of the range
  return c;
}

// Rows that a buffer needs, and one more that nobody may touch.
size_t room(const Case& c, int ranks, bool exact) { return static_cast<size_t>(exact ? c.rows : (c.rows + ranks - 1) / ranks * ranks) + 1; }

bool run(std::vector<Rank>& ranks, const std::vector<Case>& cases) {
  static uint64_t key = 0;
  const int n = static_cast<int>(ranks.size());
  const uint64_t first_key = key;
  key += cases.size();
  std::vector<int> wrong(ranks.size()), touched(ranks.size());
  const bool ok = on_ranks(ranks, [&](Rank& r, int self) {
    std::vector<void*> at(cases.size());
    std::vector<std::vector<int32_t>> got(cases.size());
    for (size_t k = 0; k < cases.size(); ++k) {
      const Case& c = cases[k];
      const bool exact = n == 3 && !c.recorded;
      got[k].assign(room(c, n, exact) * c.per_row, kUntouched);
      const int slice = (c.rows + n - 1) / n, from = std::min(self * slice, c.rows), to = std::min(from + slice, c.rows);
      std::copy(c.want.begin() + static_cast<long>(from) * c.per_row, c.want.begin() + static_cast<long>(to) * c.per_row,
                got[k].begin() + static_cast<long>(from) * c.per_row);
      CHECK_OK(onecat_vram_alloc(r.sess, got[k].size() * 4, &at[k]));
      CHECK_OK(onecat_memcpy_h2d_async(at[k], got[k].data(), got[k].size() * 4, r.st));
    }
    CHECK_OK(onecat_stream_sync(r.st));
    for (size_t k = 0; k < cases.size(); ++k) {
      const Case& c = cases[k];
      auto gather = [&] { return onecat_comm_all_gather_positions(r.comm, static_cast<int32_t*>(at[k]), c.rows, c.per_row, r.st); };
      if (c.recorded) {
        CHECK_OK(onecat_graph_begin_capture(r.graphs, r.st));
        const OnecatStatus st = gather();
        CHECK_OK(onecat_graph_end_capture(r.graphs, first_key + k, r.st));
        CHECK_OK(st);
        CHECK_OK(onecat_graph_launch(r.graphs, first_key + k, r.st));
      } else {
        CHECK_OK(gather());
      }
    }
    for (size_t k = 0; k < cases.size(); ++k) CHECK_OK(onecat_memcpy_d2h_async(got[k].data(), at[k], got[k].size() * 4, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    for (size_t k = 0; k < cases.size(); ++k) {
      const size_t all = cases[k].want.size(), row = static_cast<size_t>(cases[k].per_row);
      for (size_t i = 0; i < all; ++i) wrong[self] += got[k][i] != cases[k].want[i];
      for (size_t i = got[k].size() - row; i < got[k].size(); ++i) touched[self] += got[k][i] != kUntouched;
      onecat_vram_free(r.sess, at[k]);
    }
    return true;
  });
  int all_wrong = 0, all_touched = 0;
  for (size_t i = 0; i < ranks.size(); ++i) {
    all_wrong += wrong[i];
    all_touched += touched[i];
  }
  const bool good = ok && all_wrong == 0 && all_touched == 0;
  std::printf("[%s] %d ranks, %zu gathers, the first with %d rows of %d: %d wrong positions, %d behind the last row changed\n",
              good ? "PASS" : "FAIL", n, cases.size(), cases[0].rows, cases[0].per_row, all_wrong, all_touched);
  return good;
}

bool speed(std::vector<Rank>& ranks, int rows, int rounds) {
  std::vector<double> us(ranks.size());
  const bool ok = on_ranks(ranks, [&](Rank& r, int self) {
    void* at = nullptr;
    CHECK_OK(onecat_vram_alloc(r.sess, static_cast<size_t>(rows + 3) * 2048 * 4, &at));
    CHECK_OK(onecat_memset_async(at, 0, static_cast<size_t>(rows) * 2048 * 4, r.st));
    CHECK_OK(onecat_comm_barrier(r.comm, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < rounds; ++k) CHECK_OK(onecat_comm_all_gather_positions(r.comm, static_cast<int32_t*>(at), rows, 2048, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    us[self] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / rounds;
    onecat_vram_free(r.sess, at);
    return true;
  });
  std::printf("       %d ranks, %4d rows of 2048: %8.1f us\n", static_cast<int>(ranks.size()), rows, *std::max_element(us.begin(), us.end()));
  return ok;
}

bool with_ranks(int n, int rounds) {
  std::vector<Rank> ranks(static_cast<size_t>(n));
  std::vector<OnecatSession> sessions(ranks.size());
  std::vector<OnecatComm> comms(ranks.size());
  bool ok = true;
  for (int i = 0; i < n && ok; ++i) {
    ok = onecat_session_create(i, &ranks[i].sess) == ONECAT_OK;
    sessions[i] = ranks[i].sess;
  }
  ok = ok && onecat_comm_create_local_p2p(sessions.data(), n, comms.data()) == ONECAT_OK;
  for (int i = 0; i < n && ok; ++i) {
    ranks[i].comm = comms[i];
    ranks[i].st = onecat_session_compute_stream(ranks[i].sess);
    ok = onecat_session_bind_thread(ranks[i].sess) == ONECAT_OK && onecat_graph_cache_create(ranks[i].sess, &ranks[i].graphs) == ONECAT_OK;
  }
  if (!ok) {
    std::fprintf(stderr, "[FAIL] setup of %d ranks: %s\n", n, onecat_last_error());
    return false;
  }
  std::mt19937 rng(static_cast<uint32_t>(n));
  for (const int per_row : {128, 2048}) {
    for (const int rows : {1, 2, 4, 7, 300, 1024}) ok = run(ranks, {make_case(rows, per_row, false, rng)}) && ok;
  }
  std::vector<Case> mix;
  for (int k = 0; k < 30; ++k) mix.push_back(make_case(1 + static_cast<int>(rng() % 500), 2048, n == 2 && k % 3 == 0, rng));
  ok = run(ranks, mix) && ok;
  if (rounds > 0) {
    for (const int rows : {8, 256, 1024, 2048}) ok = speed(ranks, rows, rounds) && ok;
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices < 2) {
    std::printf("[SKIP] needs 2 GPUs, found %d\n", devices);
    return 0;
  }
  bool ok = true;
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 0, only = argc > 2 ? std::atoi(argv[2]) : 0;
  for (int n = 2; n <= std::min(devices, kMostRanks); ++n) {
    if (only == 0 || n == only) ok = with_ranks(n, rounds) && ok;
  }
  std::printf("%s\n", ok ? "PASS" : "FAILED");
  std::fflush(stdout);
  std::_Exit(ok ? 0 : 1);
}
