// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Sum over three cards in 8 bits with residual add and norm, against the same arithmetic on the CPU.
//
// The residual stream has to match bit for bit on all ranks, whatever way the numbers take. Then many
// sums of all kinds follow each other without a sync, some recorded, mixed with the FP16 ring that uses the same stages, and some rows start
// late because other work holds the card. Last the speed against the FP16 ring plus norm; it means something only on three real cards.
// Usage: test_sum8_norm [rounds of the speed test]
#include "comm/comm_internal.hpp"
#include "comm/nvlink_comm_common.cuh"
#include "onecat/comm.h"
#include "onecat/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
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
constexpr int kWidth = 6144;
constexpr int kMostRows = 2048;
constexpr float kEps = 1e-5f;
constexpr size_t kRowBytes = kWidth * 2;

uint16_t bits(__half h) { uint16_t u; std::memcpy(&u, &h, 2); return u; }
__half half(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return h; }
float value(uint16_t u) { return __half2float(half(u)); }
uint16_t rounded(float v) { return bits(__float2half_rn(v)); }

// 16 numbers rounded as the cards do it: a power of two with three more mantissa bits as the scale, 127 steps on each side.
void round8(const float* in, float* out) {
  float top = 0.0f;
  bool finite = true;
  for (int i = 0; i < 16; ++i) {
    finite = finite && std::fabs(in[i]) < 65520.0f;
    top = std::max(top, std::fabs(in[i]));
  }
  if (!finite) {
    std::fill(out, out + 16, std::numeric_limits<float>::quiet_NaN());
    return;
  }
  const float exact = top * (1.0f / 127.0f);
  uint32_t u;
  std::memcpy(&u, &exact, 4);
  u = std::max((u + 0xFFFFFu) >> 20, 840u) << 20;
  float scale;
  std::memcpy(&scale, &u, 4);
  const float steps = 1.0f / scale;
  for (int i = 0; i < 16; ++i) out[i] = (std::fma(in[i], steps, 12583039.0f) - 12583039.0f) * scale;
}

struct Data {
  std::vector<uint16_t> part[kRanks], residual, weight;
};

Data make_data(uint32_t seed) {
  Data d;
  std::mt19937 rng(seed);
  std::normal_distribution<float> gauss;
  const size_t n = static_cast<size_t>(kMostRows) * kWidth;
  std::vector<float> table(1 << 16);
  for (auto& v : table) v = gauss(rng);
  auto next = [&] { return table[rng() & 0xFFFFu]; };
  for (int r = 0; r <= kRanks; ++r) {
    auto& out = r < kRanks ? d.part[r] : d.residual;
    out.resize(n);
    for (int row = 0; row < kMostRows; ++row) {
      const float size = row % 31 == 30 ? 0.0f : std::pow(10.0f, static_cast<float>(row % 7) - 5.0f) * (r == kRanks ? 3.0f : 1.0f);
      for (int c = 0; c < kWidth; ++c) {
        const float v = next() * size;
        out[static_cast<size_t>(row) * kWidth + c] = rounded((rng() & 1023u) == 0u ? v * 40.0f : v);
      }
    }
  }
  d.weight.resize(kWidth);
  for (auto& v : d.weight) v = rounded(0.5f + 0.1f * next());
  return d;
}

// How numbers travel. All parts go to `rank`, which adds them and sends the sum back, or `rank` sends its part to the rank before it, which
// adds its own and sends on: every hop rounds.
struct Way {
  int rank;
  bool chain;
};

// The residual stream and the normed one after a step over the first `rows` rows, with `way(row, col)`.
struct Want {
  std::vector<uint16_t> residual;
  std::vector<float> normed;
};

Want expected(const Data& d, int rows, const std::function<Way(int, int)>& way) {
  Want w;
  w.residual.resize(static_cast<size_t>(rows) * kWidth);
  w.normed.resize(w.residual.size());
  std::vector<std::thread> crew;
  const int threads = 16;
  for (int t = 0; t < threads; ++t) {
    crew.emplace_back([&, t] {
      for (int row = t; row < rows; row += threads) {
        const size_t at = static_cast<size_t>(row) * kWidth;
        double squares = 0.0;
        for (int c = 0; c < kWidth; c += 16) {
          const auto [first, chain] = way(row, c);
          const int after = (first + 1) % 3, before = (first + 2) % 3;
          float sum[16], part[16], sent[16];
          for (int i = 0; i < 16; ++i) sum[i] = value(d.part[first][at + c + i]);
          for (const int peer : {chain ? before : after, chain ? after : before}) {
            for (int i = 0; i < 16; ++i) part[i] = value(d.part[peer][at + c + i]);
            round8(chain ? sum : part, sent);
            for (int i = 0; i < 16; ++i) sum[i] = (chain ? part[i] : sum[i]) + sent[i];
          }
          round8(sum, sent);
          for (int i = 0; i < 16; ++i) {
            const uint16_t h = rounded(sent[i] + value(d.residual[at + c + i]));
            w.residual[at + c + i] = h;
            squares += static_cast<double>(value(h)) * value(h);
          }
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(squares / kWidth + kEps));
        for (int c = 0; c < kWidth; ++c) w.normed[at + c] = value(w.residual[at + c]) * inv * value(d.weight[c]);
      }
    });
  }
  for (auto& t : crew) t.join();
  return w;
}

// Small steps: the chain ends at the rank with the narrow link, so that the link between the other two carries the numbers twice.
Way small_way(int light, int col) { return {light < 0 ? col / 512 * 3 / (kWidth / 512) : (light + 2) % 3, true}; }

// Large steps: every rank adds a third of the rows. To a rank with a narrow link the parts of the others come joined.
Way large_way(int light, int rows, int row) {
  int owner = 0;
  for (int end = 0; owner < 2; ++owner) {
    end += rows / 3 + (owner < rows % 3 ? 1 : 0);
    if (row < end) break;
  }
  if (owner == light) return {(light + 2) % 3, true};
  return {owner, false};
}

struct Rank {
  OnecatSession sess = nullptr;
  OnecatComm comm = nullptr;
  OnecatGraphCache graphs = nullptr;
  OnecatStream st = nullptr;
  char *part = nullptr, *residual = nullptr, *weight = nullptr;  // inputs, never written
  char *a = nullptr, *b = nullptr;                               // the step's own copies
};

bool setup(Rank& r, int rank, const Data& d) {
  void* p[5] = {};
  const size_t all = static_cast<size_t>(kMostRows) * kRowBytes, sizes[5] = {all, all, kRowBytes, all, all};
  for (int i = 0; i < 5; ++i) CHECK_OK(onecat_vram_alloc(r.sess, sizes[i], &p[i]));
  r.part = static_cast<char*>(p[0]); r.residual = static_cast<char*>(p[1]); r.weight = static_cast<char*>(p[2]);
  r.a = static_cast<char*>(p[3]); r.b = static_cast<char*>(p[4]);
  CHECK_OK(onecat_memcpy_h2d_async(r.part, d.part[rank].data(), all, r.st));
  CHECK_OK(onecat_memcpy_h2d_async(r.residual, d.residual.data(), all, r.st));
  CHECK_OK(onecat_memcpy_h2d_async(r.weight, d.weight.data(), kRowBytes, r.st));
  CHECK_OK(onecat_stream_sync(r.st));
  return true;
}

bool on_ranks(Rank (&ranks)[kRanks], const std::function<bool(Rank&, int)>& body) {
  bool ok[kRanks] = {};
  std::vector<std::thread> threads;
  for (int i = 0; i < kRanks; ++i) {
    threads.emplace_back([&, i] { ok[i] = onecat_session_bind_thread(ranks[i].sess) == ONECAT_OK && body(ranks[i], i); });
  }
  for (auto& t : threads) t.join();
  return ok[0] && ok[1] && ok[2];
}

OnecatCommRmsNormDesc desc_of(const Rank& r, int rows) {
  OnecatCommRmsNormDesc d{};
  d.hidden_inout = r.a;
  d.residual_inout = r.b;
  d.norm_weight = r.weight;
  d.num_tokens = rows;
  d.hidden_size = kWidth;
  d.eps = kEps;
  return d;
}

bool prepare(Rank& r, int rows) {
  CHECK_OK(onecat_memcpy_d2d_async(r.a, r.part, rows * kRowBytes, r.st));
  CHECK_OK(onecat_memcpy_d2d_async(r.b, r.residual, rows * kRowBytes, r.st));
  return true;
}

bool sum8(Rank& r, int rows) {
  const OnecatCommRmsNormDesc d = desc_of(r, rows);
  CHECK_OK(onecat_comm_all_reduce_rms_norm_q8(r.comm, &d, r.st));
  return true;
}

// Today's way in FP16: the ring, then add and norm.
bool ring16(Rank& r, int rows) {
  CHECK_OK(onecat_comm_all_reduce_ex(r.comm, r.a, r.a, static_cast<size_t>(rows) * kWidth, ONECAT_DTYPE_FP16, ONECAT_COMM_AR_FLAG_FAST_RING, r.st));
  CHECK_OK(onecat::comm::launch_rms_norm_residual_fp16(r.comm->device_id, r.a, r.b, r.weight, kEps, false, rows, kWidth, r.st));
  return true;
}

// Rows of `got` (the residual stream, then the normed one) that differ from `want`.
int wrong_rows(const Want& want, const std::vector<uint16_t>& got, int rows, float* worst) {
  int wrong = 0;
  const size_t n = static_cast<size_t>(rows) * kWidth;
  for (int row = 0; row < rows; ++row) {
    bool bad = std::memcmp(&want.residual[static_cast<size_t>(row) * kWidth], &got[static_cast<size_t>(row) * kWidth], kRowBytes) != 0;
    for (int c = 0; c < kWidth; ++c) {
      const size_t at = static_cast<size_t>(row) * kWidth + c;
      const float w = want.normed[at], off = std::fabs(value(got[n + at]) - w) / std::max(std::fabs(w), 1e-4f);
      *worst = std::max(*worst, off);
      bad = bad || !(off < 2e-3f);
    }
    wrong += bad;
  }
  return wrong;
}

bool run_case(Rank (&ranks)[kRanks], const Data& d, int rows, int light, bool recorded) {
  static uint64_t key = 1000;
  ++key;
  ranks[0].comm->p2p_group->light_rank = light;
  const bool engines = rows > 126 && !recorded;
  const Want want = expected(d, rows, [&](int row, int col) { return engines ? large_way(light, rows, row) : small_way(light, col); });
  std::vector<uint16_t> got[kRanks];
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    if (recorded) {
      CHECK_OK(onecat_graph_begin_capture(r.graphs, r.st));
      const bool fine = sum8(r, rows);
      CHECK_OK(onecat_graph_end_capture(r.graphs, key, r.st));
      if (!fine) return false;
    }
    if (!prepare(r, rows)) return false;
    if (recorded) CHECK_OK(onecat_graph_launch(r.graphs, key, r.st));
    else if (!sum8(r, rows)) return false;
    got[i].resize(2 * static_cast<size_t>(rows) * kWidth);
    CHECK_OK(onecat_memcpy_d2h_async(got[i].data(), r.b, rows * kRowBytes, r.st));
    CHECK_OK(onecat_memcpy_d2h_async(got[i].data() + static_cast<size_t>(rows) * kWidth, r.a, rows * kRowBytes, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    return true;
  });
  if (!ok) return false;
  float worst = 0.0f;
  int wrong = 0;
  for (auto& g : got) wrong += wrong_rows(want, g, rows, &worst);
  const bool agree = got[0] == got[1] && got[0] == got[2];
  // What the rounding costs against the exact sum.
  double off = 0.0, all = 0.0;
  for (size_t k = 0; k < static_cast<size_t>(rows) * kWidth; ++k) {
    const double exact = static_cast<double>(value(d.part[0][k])) + value(d.part[1][k]) + value(d.part[2][k]);
    const double size = std::pow(10.0, static_cast<double>((k / kWidth) % 7) - 5.0), before = value(d.residual[k]);
    off += std::pow((value(want.residual[k]) - before - exact) / size, 2);
    all += std::pow(exact / size, 2);
  }
  std::printf("[%s] %4d rows, %s, rank with the narrow link: %2d | wrong rows %d, ranks agree: %s, error of the sum %.2f %%, of the norm %.1e\n",
              wrong == 0 && agree ? "PASS" : "FAIL", rows, engines ? "copy engines" : (recorded ? "recorded    " : "small kernel"), light, wrong,
              agree ? "yes" : "NO", 100.0 * std::sqrt(off / all), worst);
  return wrong == 0 && agree;
}

// Not a number stays one on every rank, and nobody waits for ever.
bool run_not_finite(Rank (&ranks)[kRanks], int rows) {
  ranks[0].comm->p2p_group->light_rank = -1;
  std::vector<uint16_t> got[kRanks];
  const uint16_t inf = 0x7C00u, nan = 0x7FFFu;
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    if (!prepare(r, rows)) return false;
    if (i == 1) CHECK_OK(onecat_memcpy_h2d_async(r.a + 100 * 2, &nan, 2, r.st));
    if (i == 2) CHECK_OK(onecat_memcpy_h2d_async(r.a + (static_cast<size_t>(rows) * kWidth - 1) * 2, &inf, 2, r.st));
    if (!sum8(r, rows)) return false;
    got[i].resize(static_cast<size_t>(rows) * kWidth);
    CHECK_OK(onecat_memcpy_d2h_async(got[i].data(), r.b, rows * kRowBytes, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    return true;
  });
  bool good = ok;
  for (auto& g : got) good = good && std::isnan(value(g[100])) && std::isnan(value(g.back())) && !std::isnan(value(g[200]));
  std::printf("[%s] %4d rows with a NaN and an infinite number\n", good ? "PASS" : "FAIL", rows);
  return good;
}

// Steps of all kinds one behind the other as fast as they launch.
bool run_mix(Rank (&ranks)[kRanks], const Data& d, int count, int most_small, uint32_t seed, int light) {
  struct Step { int rows; int kind; };  // kind 0: launched, 1: recorded, 2: FP16 ring
  std::mt19937 rng(seed);
  ranks[0].comm->p2p_group->light_rank = light;
  std::vector<Step> steps;
  for (int k = 0; k < count; ++k) {
    const int kind = static_cast<int>(rng() % 3), small = 1 + static_cast<int>(rng() % most_small);
    steps.push_back({kind == 0 && rng() % 2 == 0 ? 127 + static_cast<int>(rng() % 200) : small, kind});
  }
  constexpr int kKeep = 330;
  const size_t slot = static_cast<size_t>(kKeep) * kRowBytes;
  std::vector<uint16_t> got[kRanks];
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    void* keep = nullptr;
    CHECK_OK(onecat_vram_alloc(r.sess, slot * steps.size(), &keep));
    for (size_t k = 0; k < steps.size(); ++k) {
      if (steps[k].kind != 1) continue;
      CHECK_OK(onecat_graph_begin_capture(r.graphs, r.st));
      const bool fine = sum8(r, steps[k].rows);
      CHECK_OK(onecat_graph_end_capture(r.graphs, 5000 + seed * 1000 + k, r.st));
      if (!fine) return false;
    }
    for (size_t k = 0; k < steps.size(); ++k) {
      const Step& s = steps[k];
      if (!prepare(r, s.rows)) return false;
      if (s.kind == 1) CHECK_OK(onecat_graph_launch(r.graphs, 5000 + seed * 1000 + k, r.st));
      else if (!(s.kind == 0 ? sum8(r, s.rows) : ring16(r, s.rows))) return false;
      CHECK_OK(onecat_memcpy_d2d_async(static_cast<char*>(keep) + k * slot, r.b, s.rows * kRowBytes, r.st));
    }
    got[i].resize(slot / 2 * steps.size());
    CHECK_OK(onecat_memcpy_d2h_async(got[i].data(), keep, slot * steps.size(), r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    onecat_vram_free(r.sess, keep);
    return true;
  });
  if (!ok) return false;
  int wrong = 0, differ = 0;
  for (size_t k = 0; k < steps.size(); ++k) {
    const Step& s = steps[k];
    const size_t at = k * slot / 2, bytes = s.rows * kRowBytes;
    for (int i = 1; i < kRanks; ++i) differ += std::memcmp(&got[0][at], &got[i][at], bytes) != 0;
    if (s.kind == 2) continue;
    const bool engines = s.kind == 0 && s.rows > 126;
    const Want want = expected(d, s.rows, [&](int row, int col) { return engines ? large_way(light, s.rows, row) : small_way(light, col); });
    wrong += std::memcmp(&got[0][at], want.residual.data(), bytes) != 0;
  }
  std::printf("[%s] %d steps without a sync, one in three recorded, one in three in FP16: %d wrong, %d differ between ranks\n",
              wrong + differ == 0 ? "PASS" : "FAIL", count, wrong, differ);
  return wrong + differ == 0;
}

// Fills a card. One block in eight leaves early, the others stay ten times as long.
__global__ void busy_kernel(long long cycles) {
  const long long since = clock64(), stay = blockIdx.x % 8u == 0u ? cycles : 10 * cycles;
  while (clock64() - since < stay) {
  }
}

// Other work holds most of the card when a step begins, so some of its rows start long after its first ones are done. They have to find the
// stage of their own step, not that of the next one.
bool run_late(Rank (&ranks)[kRanks], const Data& d, int rows, int light) {
  ranks[0].comm->p2p_group->light_rank = light;
  constexpr int kSteps = 6;  // in turn in 8 bits and in FP16, without a sync between them
  const size_t n = static_cast<size_t>(rows) * kWidth;
  std::vector<uint16_t> got[kRanks];
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    OnecatStream other = nullptr;
    void* keep = nullptr;
    int sms = 0;
    CHECK_OK(onecat_stream_create(r.sess, 0, &other));
    CHECK_OK(onecat_vram_alloc(r.sess, kSteps * n * 2, &keep));
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, r.comm->device_id) != cudaSuccess) return false;
    for (int k = 0; k < kSteps; ++k) {
      busy_kernel<<<2 * sms, 1024, 0, onecat::detail::unwrap_stream(other)>>>(200000);
      std::this_thread::sleep_for(std::chrono::microseconds(60));
      if (!prepare(r, rows) || !(k % 2 == 0 ? sum8(r, rows) : ring16(r, rows))) return false;
      CHECK_OK(onecat_memcpy_d2d_async(static_cast<char*>(keep) + k * n * 2, r.b, n * 2, r.st));
      CHECK_OK(onecat_stream_sync(other));
    }
    got[i].resize(kSteps * n);
    CHECK_OK(onecat_memcpy_d2h_async(got[i].data(), keep, kSteps * n * 2, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    onecat_vram_free(r.sess, keep);
    onecat_stream_destroy(other);
    return true;
  });
  if (!ok) return false;
  const Want want = expected(d, rows, [&](int, int col) { return small_way(light, col); });
  int wrong = 0;
  for (int k = 0; k < kSteps; k += 2) wrong += std::memcmp(&got[0][k * n], want.residual.data(), n * 2) != 0;
  const bool agree = got[0] == got[1] && got[0] == got[2];
  std::printf("[%s] %4d rows, some of which start late, rank with the narrow link: %2d | %d of %d steps wrong, ranks agree: %s\n",
              wrong == 0 && agree ? "PASS" : "FAIL", rows, light, wrong, kSteps / 2, agree ? "yes" : "NO");
  return wrong == 0 && agree;
}

bool run_speed(Rank (&ranks)[kRanks], int rows, int light, int rounds) {
  ranks[0].comm->p2p_group->light_rank = light;
  static uint64_t key = 100000;
  key += 2;
  double us[2][kRanks] = {};
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    if (!prepare(r, rows)) return false;
    for (int kind = 0; kind < 2; ++kind) {
      auto once = [&] { return kind == 0 ? ring16(r, rows) : sum8(r, rows); };
      if (rows <= 126) {
        CHECK_OK(onecat_graph_begin_capture(r.graphs, r.st));
        bool fine = true;
        for (int k = 0; k < 16; ++k) fine = fine && once();
        CHECK_OK(onecat_graph_end_capture(r.graphs, key + kind, r.st));
        if (!fine) return false;
      }
      CHECK_OK(onecat_comm_barrier(r.comm, r.st));
      CHECK_OK(onecat_stream_sync(r.st));
      const auto t0 = std::chrono::steady_clock::now();
      for (int k = 0; k < rounds; ++k) {
        if (rows <= 126) CHECK_OK(onecat_graph_launch(r.graphs, key + kind, r.st));
        else if (!once()) return false;
      }
      CHECK_OK(onecat_stream_sync(r.st));
      us[kind][i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / rounds / (rows <= 126 ? 16 : 1);
    }
    return true;
  });
  if (!ok) return false;
  const double before = *std::max_element(us[0], us[0] + 3), now = *std::max_element(us[1], us[1] + 3);
  std::printf("       %4d rows, rank with the narrow link: %2d | FP16 ring + norm %8.1f us | 8 bits %8.1f us | %.2fx\n", rows, light, before, now,
              before / now);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 0;
  int32_t devices = 0;
  if (onecat_device_count(&devices) != ONECAT_OK || devices < kRanks) {
    std::printf("[SKIP] needs %d GPUs, found %d\n", kRanks, devices);
    return 0;
  }
  Rank ranks[kRanks];
  OnecatSession sessions[kRanks];
  OnecatComm comms[kRanks];
  bool ok = rounded(1.0f) == 0x3C00u;  // the host knows FP16
  for (int i = 0; i < kRanks && ok; ++i) {
    ok = onecat_session_create(i, &ranks[i].sess) == ONECAT_OK;
    sessions[i] = ranks[i].sess;
  }
  ok = ok && onecat_comm_create_local_p2p(sessions, kRanks, comms) == ONECAT_OK;
  if (ok && !onecat_comm_has_nvlink_p2p(comms[0])) {
    std::printf("[SKIP] no peer access between the GPUs\n");
    return 0;
  }
  const Data data = make_data(3u);
  const int found = ok ? comms[0]->p2p_group->light_rank : -1;
  for (int i = 0; i < kRanks && ok; ++i) {
    ranks[i].comm = comms[i];
    ranks[i].st = onecat_session_compute_stream(ranks[i].sess);
    ok = onecat_session_bind_thread(ranks[i].sess) == ONECAT_OK && onecat_graph_cache_create(ranks[i].sess, &ranks[i].graphs) == ONECAT_OK &&
         setup(ranks[i], i, data);
  }
  if (!ok) {
    std::fprintf(stderr, "[FAIL] setup: %s\n", onecat_last_error());
    return 1;
  }
  // Ranks that share a card cannot have all blocks of more rows on it at once.
  char bus[2][32] = {};
  const bool one_card = cudaDeviceGetPCIBusId(bus[0], 32, 0) != cudaSuccess || cudaDeviceGetPCIBusId(bus[1], 32, 1) != cudaSuccess ||
                        std::strcmp(bus[0], bus[1]) == 0;
  (void)cudaGetLastError();
  const int most_small = one_card ? 64 : 126;
  std::printf("three ranks on %s; the card with the narrowest link: %d\n", one_card ? "one card" : "three cards", found);
  for (const int light : {-1, 0, 1, 2}) {
    for (const int rows : {1, 2, 7, most_small}) ok = run_case(ranks, data, rows, light, false) && ok;
    ok = run_case(ranks, data, 9, light, true) && ok;
    for (const int rows : {127, 1000}) ok = run_case(ranks, data, rows, light, false) && ok;
  }
  ok = run_case(ranks, data, kMostRows, found, false) && ok;
  for (const int rows : {3, 200}) ok = run_not_finite(ranks, rows) && ok;
  for (uint32_t seed = 1; seed <= 4; ++seed) ok = run_mix(ranks, data, 40, std::min(most_small, 48), seed, static_cast<int>(seed % 4) - 1) && ok;
  std::fflush(stdout);  // a step that loses rows never ends
  for (const int light : {-1, found}) ok = run_late(ranks, data, most_small, light) && ok;
  if (rounds > 0) {
    for (const int rows : {1, 4, 8, 16, 32, most_small, 256, 1024, 2048}) ok = run_speed(ranks, rows, found, rounds) && ok;
    if (found >= 0) {
      for (const int rows : {1, 8, 16, 256, 1024, 2048}) ok = run_speed(ranks, rows, -1, rounds) && ok;
    }
  }
  std::printf("%s\n", ok ? "all passed" : "FAILED");
  std::fflush(stdout);
  std::_Exit(ok ? 0 : 1);
}
