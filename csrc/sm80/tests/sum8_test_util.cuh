// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — What the tests of the 8-bit sums share: the rounding of the cards on the CPU, the ways numbers take, three ranks in threads.
#pragma once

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

#define CHECK_OK(expr)                                                                                                        \
  do {                                                                                                                        \
    const OnecatStatus st_ = (expr);                                                                                          \
    if (st_ != ONECAT_OK) {                                                                                                   \
      std::fprintf(stderr, "[FAIL] line %d: %s returned %d (%s)\n", __LINE__, #expr, static_cast<int>(st_), onecat_last_error()); \
      return false;                                                                                                           \
    }                                                                                                                         \
  } while (0)

namespace sum8_test {

inline constexpr int kRanks = 3;

inline uint16_t bits(__half h) { uint16_t u; std::memcpy(&u, &h, 2); return u; }
inline __half half(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return h; }
inline float value(uint16_t u) { return __half2float(half(u)); }
inline uint16_t rounded(float v) { return bits(__float2half_rn(v)); }

// 16 numbers rounded as the cards do it: a power of two with three more mantissa bits as the scale, 127 steps on each side.
inline void round8(const float* in, float* out) {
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

// How numbers travel. All parts go to `rank`, which adds them and sends the sum back, or `rank` sends its part to the rank before it, which
// adds its own and sends on: every hop rounds.
struct Way {
  int rank;
  bool chain;
};

// Large steps: every rank adds a third of the rows. To a rank with a narrow link the parts of the others come joined.
inline Way large_way(int light, int rows, int row) {
  int owner = 0;
  for (int end = 0; owner < 2; ++owner) {
    end += rows / 3 + (owner < rows % 3 ? 1 : 0);
    if (row < end) break;
  }
  if (owner == light) return {(light + 2) % 3, true};
  return {owner, false};
}

/// What every rank has, whatever is tested.
struct RankBase {
  OnecatSession sess = nullptr;
  OnecatComm comm = nullptr;
  OnecatGraphCache graphs = nullptr;
  OnecatStream st = nullptr;
};

template <class Rank, class Body>
bool on_ranks(Rank (&ranks)[kRanks], const Body& body) {
  bool ok[kRanks] = {};
  std::vector<std::thread> threads;
  for (int i = 0; i < kRanks; ++i) {
    threads.emplace_back([&, i] { ok[i] = onecat_session_bind_thread(ranks[i].sess) == ONECAT_OK && body(ranks[i], i); });
  }
  for (auto& t : threads) t.join();
  return ok[0] && ok[1] && ok[2];
}

}  // namespace sum8_test
