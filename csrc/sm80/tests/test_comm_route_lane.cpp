// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Routed-expert all-reduce next to a wide-residual all-reduce on a second stream.
// Both are sentinel-push collectives. The route-sum one has its own mailbox, so a graph that runs
// them at the same time must give the same bits as running them one after the other.
#include "onecat/comm.h"
#include "onecat/runtime.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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
constexpr int kHidden = 5632;
constexpr int kLatent = 1536;
constexpr int kStreams = 3;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kChain = 24;  // blocks per graph, like a decode pass

// FP16 bits of a value in [-2, 2) built from random mantissa bits (never the 0x7F7F sentinel).
uint16_t random_half(std::mt19937& rng) {
  const uint32_t r = rng();
  return static_cast<uint16_t>(((r & 1u) << 15) | ((8u + ((r >> 1) & 7u)) << 10) | ((r >> 8) & 0x3FFu));
}

struct Rank {
  OnecatSession sess = nullptr;
  OnecatComm comm = nullptr;
  OnecatGraphCache graphs = nullptr;
  OnecatStream lane = nullptr;
  OnecatEvent fork = nullptr, join = nullptr;
  OnecatStream main = nullptr;
  void *streams = nullptr, *streams0 = nullptr, *update = nullptr, *logits = nullptr;
  void *norm = nullptr, *out1 = nullptr, *out2 = nullptr;
  void *down = nullptr, *ids = nullptr, *weights = nullptr, *latent_norm = nullptr, *routed = nullptr;
};

bool upload(OnecatSession sess, void** dst, const void* src, size_t bytes, OnecatStream st) {
  CHECK_OK(onecat_vram_alloc(sess, bytes, dst));
  CHECK_OK(onecat_memcpy_h2d_async(*dst, src, bytes, st));
  CHECK_OK(onecat_stream_sync(st));
  return true;
}

bool setup(Rank& r, int rank, int m) {
  CHECK_OK(onecat_session_bind_thread(r.sess));
  std::mt19937 rng(1000u + static_cast<uint32_t>(rank) * 7u + static_cast<uint32_t>(m));
  std::mt19937 shared(99u + static_cast<uint32_t>(m));  // same on both ranks
  std::vector<uint16_t> streams(static_cast<size_t>(m) * kStreams * kHidden), norm(kHidden), lnorm(kLatent);
  std::vector<uint16_t> update(static_cast<size_t>(m) * kHidden * kChain);
  for (auto& v : streams) v = random_half(shared);
  for (auto& v : norm) v = random_half(shared);
  for (auto& v : lnorm) v = random_half(shared);
  for (auto& v : update) v = random_half(rng);
  std::vector<float> logits = {0.3f, -0.4f, 0.1f, 0.7f, -0.2f, 0.5f, -0.6f, 0.2f, 0.9f, 0.4f, -0.1f, 0.8f};
  std::vector<float> down(static_cast<size_t>(m) * kTopK * kLatent * kChain), w(static_cast<size_t>(m) * kTopK);
  std::vector<int32_t> ids(static_cast<size_t>(m) * kTopK);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  for (auto& v : down) v = u(rng);
  for (auto& v : w) v = 0.5f + 0.4f * u(shared);
  for (auto& v : ids) v = static_cast<int32_t>(shared() % kExperts);
  const size_t hb = static_cast<size_t>(m) * kHidden * 2;
  return upload(r.sess, &r.streams0, streams.data(), streams.size() * 2, r.main) &&
         upload(r.sess, &r.streams, streams.data(), streams.size() * 2, r.main) &&
         upload(r.sess, &r.update, update.data(), update.size() * 2, r.main) &&
         upload(r.sess, &r.logits, logits.data(), logits.size() * 4, r.main) &&
         upload(r.sess, &r.norm, norm.data(), norm.size() * 2, r.main) &&
         upload(r.sess, &r.latent_norm, lnorm.data(), lnorm.size() * 2, r.main) &&
         upload(r.sess, &r.down, down.data(), down.size() * 4, r.main) &&
         upload(r.sess, &r.weights, w.data(), w.size() * 4, r.main) && upload(r.sess, &r.ids, ids.data(), ids.size() * 4, r.main) &&
         onecat_vram_alloc(r.sess, hb * kChain, &r.out1) == ONECAT_OK && onecat_vram_alloc(r.sess, hb * kChain, &r.out2) == ONECAT_OK &&
         onecat_vram_alloc(r.sess, static_cast<size_t>(m) * kLatent * 2 * kChain, &r.routed) == ONECAT_OK;
}

void release(Rank& r) {
  (void)onecat_session_bind_thread(r.sess);
  for (void* p : {r.streams, r.streams0, r.update, r.logits, r.norm, r.out1, r.out2, r.down, r.ids, r.weights, r.latent_norm, r.routed}) {
    onecat_vram_free(r.sess, p);
  }
}

// Records kChain blocks. Overlapped: the routed all-reduce of block b runs on the lane while the
// wide-residual all-reduces of the block run on the main stream.
bool record(Rank& r, int m, bool overlap) {
  CHECK_OK(onecat_session_bind_thread(r.sess));
  const size_t row = static_cast<size_t>(m) * kHidden * 2;
  auto* lg = static_cast<const float*>(r.logits);
  CHECK_OK(onecat_graph_begin_capture(r.graphs, r.main));
  CHECK_OK(onecat_memcpy_d2d_async(r.streams, r.streams0, row * kStreams, r.main));
  for (int b = 0; b < kChain; ++b) {
    const OnecatStream lane = overlap ? r.lane : r.main;
    if (overlap) {
      CHECK_OK(onecat_event_record(r.fork, r.main));
      CHECK_OK(onecat_stream_wait_event(r.lane, r.fork));
    }
    OnecatCommMoeRouteSumRmsNormDesc e{};
    e.down_f32 = static_cast<const float*>(r.down) + static_cast<size_t>(b) * m * kTopK * kLatent;
    e.expert_ids = static_cast<const int32_t*>(r.ids);
    e.expert_weights = static_cast<const float*>(r.weights);
    e.norm_weight = r.latent_norm;
    e.output = static_cast<char*>(r.routed) + static_cast<size_t>(b) * m * kLatent * 2;
    e.num_tokens = m;
    e.num_experts = kExperts;
    e.top_k = kTopK;
    e.hidden_size = kLatent;
    e.eps = 1e-5f;
    CHECK_OK(onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(r.comm, &e, lane));
    if (overlap) CHECK_OK(onecat_event_record(r.join, r.lane));

    OnecatCommWideResDesc d{};
    d.streams_in = r.streams;
    d.streams_out = r.streams;
    d.update_partial = static_cast<char*>(r.update) + static_cast<size_t>(b) * row;
    d.write_logit = lg;
    d.retention_logit = lg + 3;
    d.read_logit1 = lg + 6;
    d.norm_weight1 = r.norm;
    d.out1 = static_cast<char*>(r.out1) + static_cast<size_t>(b) * row;
    d.num_tokens = m;
    d.num_streams = kStreams;
    d.hidden_size = kHidden;
    d.max_forget = 0.5f;
    d.eps1 = d.eps2 = 1e-5f;
    CHECK_OK(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(r.comm, &d, r.main));
    if (overlap) CHECK_OK(onecat_stream_wait_event(r.main, r.join));
    d.read_logit2 = lg + 9;
    d.norm_weight2 = r.norm;
    d.out2 = static_cast<char*>(r.out2) + static_cast<size_t>(b) * row;
    CHECK_OK(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(r.comm, &d, r.main));
  }
  CHECK_OK(onecat_graph_end_capture(r.graphs, overlap ? 2u : 1u, r.main));
  return true;
}

bool run_and_fetch(Rank (&ranks)[kRanks], int m, uint64_t key, std::vector<char> (&out)[kRanks]) {
  const size_t row = static_cast<size_t>(m) * kHidden * 2 * kChain, lrow = static_cast<size_t>(m) * kLatent * 2 * kChain;
  for (Rank& r : ranks) {
    CHECK_OK(onecat_session_bind_thread(r.sess));
    CHECK_OK(onecat_memset_async(r.out1, 0, row, r.main));
    CHECK_OK(onecat_memset_async(r.out2, 0, row, r.main));
    CHECK_OK(onecat_memset_async(r.routed, 0, lrow, r.main));
    CHECK_OK(onecat_graph_launch(r.graphs, key, r.main));
  }
  for (int i = 0; i < kRanks; ++i) {
    Rank& r = ranks[i];
    CHECK_OK(onecat_session_bind_thread(r.sess));
    out[i].resize(2 * row + lrow);
    CHECK_OK(onecat_memcpy_d2h_async(out[i].data(), r.out1, row, r.main));
    CHECK_OK(onecat_memcpy_d2h_async(out[i].data() + row, r.out2, row, r.main));
    CHECK_OK(onecat_memcpy_d2h_async(out[i].data() + 2 * row, r.routed, lrow, r.main));
    CHECK_OK(onecat_stream_sync(r.main));
  }
  return true;
}

bool run_case(Rank (&ranks)[kRanks], int m, int repeats) {
  for (int i = 0; i < kRanks; ++i) {
    if (!setup(ranks[i], i, m) || !record(ranks[i], m, false) || !record(ranks[i], m, true)) return false;
  }
  std::vector<char> want[kRanks], got[kRanks];
  if (!run_and_fetch(ranks, m, 1u, want)) return false;
  bool nonzero = false;
  for (char c : want[0]) nonzero |= c != 0;
  if (!nonzero || want[0] != want[1]) {
    std::fprintf(stderr, "[FAIL] m=%d: sequential reference is empty or differs between ranks\n", m);
    return false;
  }
  for (int it = 0; it < repeats; ++it) {
    if (!run_and_fetch(ranks, m, (it % 5 == 4) ? 1u : 2u, got)) return false;
    if (got[0] != want[0] || got[1] != want[1]) {
      std::fprintf(stderr, "[FAIL] m=%d: overlapped all-reduces differ from sequential (run %d)\n", m, it);
      return false;
    }
  }
  for (Rank& r : ranks) release(r);
  std::printf("[PASS] m=%d: %d runs of %d overlapped blocks, bit-exact\n", m, repeats, kChain);
  return true;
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
    Rank& r = ranks[i];
    r.comm = comms[i];
    r.main = onecat_session_compute_stream(r.sess);
    ok = onecat_session_bind_thread(r.sess) == ONECAT_OK && onecat_graph_cache_create(r.sess, &r.graphs) == ONECAT_OK &&
         onecat_stream_create(r.sess, 0, &r.lane) == ONECAT_OK && onecat_event_create(r.sess, false, &r.fork) == ONECAT_OK &&
         onecat_event_create(r.sess, false, &r.join) == ONECAT_OK;
  }
  if (!ok) std::fprintf(stderr, "[FAIL] setup: %s\n", onecat_last_error());
  for (int m : {1, 2, 3, 4, 8, 16, 33, 64}) ok = ok && run_case(ranks, m, 200);
  std::printf(ok ? "=== ROUTE LANE TESTS PASSED ===\n" : "=== FAILED ===\n");
  return ok ? 0 : 1;
}
