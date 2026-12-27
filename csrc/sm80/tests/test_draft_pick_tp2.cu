// SPDX-License-Identifier: Apache-2.0
// The word picks of a speculative round on two cards, in the order the engine runs them: a recorded graph
// with three picks (score a short word list, exchange the ranked lists, draw), then an unrecorded verify
// pick. Both cards must write the same words, and the words that come out when the host merges the lists
// of both cards without any exchange. Replays run back to back with new seeds, for 1, 2, 4 and 8 users.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"
#include "sm8_test_util.cuh"

namespace {

using namespace sm8_test;
constexpr int kRanks = 2, kWords = 34816, kWidth = 1408, kList = ONECAT_SPEC_SAMPLE_LIST;
constexpr int kSteps = 3, kRounds = 120;
int g_seqs = 2;  // users in the current pass
int verify_rows() { return g_seqs * (kSteps + 1); }

struct Rank {
  OnecatSession sess = nullptr;
  OnecatComm comm = nullptr;
  OnecatStream st = nullptr;
  OnecatGraphCache graphs = nullptr;
  std::vector<int> drafts, words, flags;  // [kRounds] times one round
  double seconds = 0.0;
};

struct Buffers {
  DevBuf w{size_t(kWords) * kWidth / 2}, s{size_t(kWords) * kWidth / 64}, ids{size_t(kWords) * 4};
  DevBuf x{size_t(kSteps * g_seqs + verify_rows()) * kWidth * 2};
  DevBuf params{g_seqs * sizeof(OnecatSpecSampleParams)};
  DevBuf local{size_t(verify_rows()) * kList * 8}, ranked{size_t(kRanks) * verify_rows() * kList * 8};
  DevBuf q_ids{size_t(g_seqs) * kSteps * kList * 4}, q_probs{size_t(g_seqs) * kSteps * kList * 4};
  DevBuf next{g_seqs * 4}, drafts{g_seqs * kSteps * 4}, words{verify_rows() * 4}, flags{verify_rows() * 4}, ws;
  static size_t ws_bytes() {
    size_t b = 0;
    check_ok(onecat_lm_head_sm8_topk_workspace_bytes(verify_rows(), kWords, kWidth, &b), "ws");
    return b;
  }
  explicit Buffers(int rank) : ws(ws_bytes()) {
    std::mt19937 g(7u + unsigned(rank));
    std::vector<uint32_t> code(w.bytes / 4);
    for (auto& c : code) c = g();
    w.put(code.data());
    const std::vector<uint16_t> scale(s.bytes / 2, 0x1800);  // 2^-9
    s.put(scale.data());
    std::vector<int> id(kWords);
    for (int i = 0; i < kWords; ++i) id[i] = rank * 131072 + 3 * i;
    ids.put(id.data());
    std::mt19937 same(99);
    std::vector<uint16_t> h(x.bytes / 2);
    for (auto& v : h) v = uint16_t((same() & 0x87FFu) | 0x3400u);
    x.put(h.data());
  }
  void score(OnecatStream st, int first_row, int rows) {
    const OnecatLmHeadScanTopkDesc d{static_cast<const char*>(x.p) + size_t(first_row) * kWidth * 2,
                                     w.p, s.p, static_cast<const int32_t*>(ids.p),
                                     static_cast<float*>(local.p),
                                     static_cast<int32_t*>(local.p) + rows * kList, ws.p, ws.bytes,
                                     rows, kWords, kWidth, kList};
    check_ok(onecat_lm_head_scan_topk(&d, st), "scan_topk");
  }
  void draw(OnecatStream st, int step) {
    const OnecatSpecSampleDraftDesc d{ranked.p, static_cast<const OnecatSpecSampleParams*>(params.p),
                                      static_cast<int32_t*>(next.p), static_cast<int32_t*>(q_ids.p),
                                      static_cast<float*>(q_probs.p), kRanks, g_seqs, kSteps, step};
    check_ok(onecat_spec_sample_draft(&d, st), "draft");
    for (int b = 0; b < g_seqs; ++b)
      check_ok(onecat_memcpy_d2d_async(static_cast<int32_t*>(drafts.p) + b * kSteps + step,
                                       static_cast<int32_t*>(next.p) + b, 4, st), "keep draft");
  }
  void verify(OnecatStream st) {
    const OnecatSpecSampleVerifyDesc d{ranked.p, static_cast<const OnecatSpecSampleParams*>(params.p),
                                       static_cast<const int32_t*>(drafts.p),
                                       static_cast<const int32_t*>(q_ids.p),
                                       static_cast<const float*>(q_probs.p),
                                       static_cast<int32_t*>(words.p), static_cast<int32_t*>(flags.p),
                                       1.0f, kRanks, g_seqs, kSteps};
    check_ok(onecat_spec_sample_verify(&d, st), "verify");
  }
  template <typename T>
  void read(std::vector<T>& to, const DevBuf& from, OnecatStream st) {
    const size_t at = to.size();
    to.resize(at + from.bytes / sizeof(T));
    check_ok(onecat_memcpy_d2h_async(&to[at], from.p, from.bytes, st), "read");
    check_ok(onecat_stream_sync(st), "sync");
  }
};

std::vector<OnecatSpecSampleParams> params_of(int round) {
  std::vector<OnecatSpecSampleParams> p;
  for (int b = 0; b < g_seqs; ++b)
    p.push_back({(round + b) % 5 == 0 ? 0.0f : 1.3f, 1.0f, 0.005f, 0, 42u + b, uint64_t(round) * 977 + b});
  return p;
}

void gather(Rank& r, Buffers& b, int rows) {
  check_ok(onecat_comm_all_gather(r.comm, b.local.p, b.ranked.p, size_t(rows) * kList * 2,
                                  ONECAT_DTYPE_INT32, r.st), "gather");
}

void run_rank(Rank& r, int rank) {
  check_ok(onecat_session_bind_thread(r.sess), "bind");
  Buffers b(rank);
  check_ok(onecat_graph_cache_create(r.sess, &r.graphs), "cache");
  check_ok(onecat_graph_begin_capture(r.graphs, r.st), "begin");
  for (int step = 0; step < kSteps; ++step) {
    b.score(r.st, step * g_seqs, g_seqs);
    gather(r, b, g_seqs);
    b.draw(r.st, step);
  }
  check_ok(onecat_graph_end_capture(r.graphs, 1, r.st), "end");
  const auto t0 = std::chrono::steady_clock::now();
  for (int round = 0; round < kRounds; ++round) {
    const auto p = params_of(round);
    check_ok(onecat_memcpy_h2d_async(b.params.p, p.data(), b.params.bytes, r.st), "params");
    check_ok(onecat_graph_launch(r.graphs, 1, r.st), "launch");
    b.score(r.st, kSteps * g_seqs, verify_rows());
    gather(r, b, verify_rows());
    b.verify(r.st);
    b.read(r.drafts, b.drafts, r.st);
    b.read(r.words, b.words, r.st);
    b.read(r.flags, b.flags, r.st);
  }
  r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The same rounds on card 0 with lists that the host merged.
int check(const Rank (&ranks)[kRanks]) {
  std::vector<std::vector<uint32_t>> lists(kSteps + 1);
  for (int rank = 0; rank < kRanks; ++rank) {
    check_ok(onecat_session_bind_thread(ranks[rank].sess), "bind");
    Buffers b(rank);
    for (int s = 0; s <= kSteps; ++s) {
      const int rows = s < kSteps ? g_seqs : verify_rows();
      b.score(ranks[rank].st, s * g_seqs, rows);
      std::vector<uint32_t> all;
      b.read(all, b.local, ranks[rank].st);
      lists[s].insert(lists[s].end(), all.begin(), all.begin() + size_t(rows) * kList * 2);
    }
  }
  const Rank& r0 = ranks[0];
  check_ok(onecat_session_bind_thread(r0.sess), "bind");
  Buffers b(0);
  std::vector<int> drafts, words, flags;
  const auto merged = [&](int s) {
    check_ok(onecat_memcpy_h2d_async(b.ranked.p, lists[s].data(), lists[s].size() * 4, r0.st), "lists");
  };
  for (int round = 0; round < kRounds; ++round) {
    const auto p = params_of(round);
    check_ok(onecat_memcpy_h2d_async(b.params.p, p.data(), b.params.bytes, r0.st), "params");
    for (int step = 0; step < kSteps; ++step) {
      merged(step);
      b.draw(r0.st, step);
    }
    merged(kSteps);
    b.verify(r0.st);
    b.read(drafts, b.drafts, r0.st);
    b.read(words, b.words, r0.st);
    b.read(flags, b.flags, r0.st);
  }
  int wrong = 0, kinds = 0;
  for (const Rank& r : ranks)
    for (size_t i = 0; i < words.size(); ++i)
      wrong += r.words[i] != words[i] || r.flags[i] != flags[i] ||
               (i < drafts.size() && r.drafts[i] != drafts[i]);
  std::sort(drafts.begin(), drafts.end());
  kinds = int(std::unique(drafts.begin(), drafts.end()) - drafts.begin());
  const bool ok = wrong == 0 && kinds > 6;
  std::printf("[%s] test_draft_pick_tp2: %d users, %d rounds on two cards, %d words differ from the host merge, "
              "%d different draft words, %.0f us per round with three reads\n",
              ok ? "PASS" : "FAIL", g_seqs, kRounds, wrong, kinds, r0.seconds / kRounds * 1e6);
  return ok ? 0 : 1;
}

}  // namespace

int main() {
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices < kRanks) {
    std::printf("[SKIP] needs %d GPUs, found %d\n", kRanks, devices);
    return 0;
  }
  Rank ranks[kRanks];
  OnecatSession sessions[kRanks];
  OnecatComm comms[kRanks];
  for (int i = 0; i < kRanks; ++i) {
    check_ok(onecat_session_create(i, &ranks[i].sess), "session");
    sessions[i] = ranks[i].sess;
    ranks[i].st = onecat_session_compute_stream(ranks[i].sess);
  }
  check_ok(onecat_comm_create_local_p2p(sessions, kRanks, comms), "comm");
  if (!onecat_comm_has_nvlink_p2p(comms[0])) {
    std::printf("[SKIP] no peer access between the two GPUs\n");
    return 0;
  }
  int failed = 0;
  for (int seqs : {1, 2, 4, 8}) {
    g_seqs = seqs;
    std::vector<std::thread> threads;
    for (int i = 0; i < kRanks; ++i) {
      ranks[i].comm = comms[i];
      ranks[i].drafts.clear();
      ranks[i].words.clear();
      ranks[i].flags.clear();
      threads.emplace_back([&, i] { run_rank(ranks[i], i); });
    }
    for (auto& t : threads) t.join();
    failed += check(ranks);
    for (Rank& r : ranks) onecat_graph_cache_destroy(r.graphs);
  }
  return failed == 0 ? 0 : 1;
}
