// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Sum over three cards in 8 bits without a norm, against the same arithmetic on the CPU.
//
// Every number has to match bit for bit on all ranks: FP16 parts in place, FP32 parts, FP32 parts with a second piece in FP16, at several
// widths, launched and recorded, on the small kernel and on the copy engines. Then many sums of all kinds follow each other without a sync,
// between the 16-bit and FP32 rings that use the same stages, and some rows start late because other work holds the card. Last the speed
// against the rings; it means something only on three real cards.
// Usage: test_sum8_plain [rounds of the speed test] [one part alone: 1 to 4 single steps, 5 many steps, 6 late and not finite ones]
#include "sum8_test_util.cuh"

namespace {

using namespace sum8_test;

constexpr int kMostWidth = 5120;
constexpr int kMostRows = 1024;
constexpr size_t kMostNumbers = static_cast<size_t>(kMostRows) * kMostWidth;

enum Kind { kFp16InPlace, kFp32, kFp32AndFp16 };
const char* const kKindNames[] = {"FP16 in place", "FP32", "FP32 + FP16"};

struct Data {
  std::vector<float> wide[kRanks];
  std::vector<uint16_t> half[kRanks], more[kRanks];
};

Data make_data(uint32_t seed) {
  Data d;
  std::mt19937 rng(seed);
  std::normal_distribution<float> gauss;
  std::vector<float> table(1 << 16);
  for (auto& v : table) v = gauss(rng);
  auto next = [&] { const uint32_t r = rng(); return table[r & 0xFFFFu] * ((r >> 22) == 0u ? 40.0f : 1.0f); };
  for (int r = 0; r < kRanks; ++r) {
    d.wide[r].resize(kMostNumbers);
    d.half[r].resize(kMostNumbers);
    d.more[r].resize(kMostNumbers);
    for (size_t i = 0; i < kMostNumbers; ++i) {
      // Every 512 numbers have another size, some none at all.
      const size_t tile = i / 512;
      const float size = tile % 61 == 60 ? 0.0f : std::pow(10.0f, static_cast<float>(tile % 7) - 5.0f);
      d.wide[r][i] = next() * size;
      d.half[r][i] = rounded(d.wide[r][i]);
      d.more[r][i] = rounded(next() * size * 0.3f);
    }
  }
  return d;
}

float number(const Data& d, Kind kind, int rank, size_t i) {
  if (kind == kFp16InPlace) return value(d.half[rank][i]);
  return kind == kFp32 ? d.wide[rank][i] : d.wide[rank][i] + value(d.more[rank][i]);
}

using WayOf = std::function<Way(int, int)>;

std::vector<uint16_t> expected(const Data& d, Kind kind, int rows, int width, const WayOf& way) {
  std::vector<uint16_t> want(static_cast<size_t>(rows) * width);
  std::vector<std::thread> crew;
  const int threads = 16;
  for (int t = 0; t < threads; ++t) {
    crew.emplace_back([&, t] {
      for (int row = t; row < rows; row += threads) {
        for (int c = 0; c < width; c += 16) {
          const size_t at = static_cast<size_t>(row) * width + c;
          const auto [first, chain] = way(row, c);
          const int after = (first + 1) % 3, before = (first + 2) % 3;
          float sum[16], part[16], sent[16];
          for (int i = 0; i < 16; ++i) sum[i] = number(d, kind, first, at + i);
          for (const int peer : {chain ? before : after, chain ? after : before}) {
            for (int i = 0; i < 16; ++i) part[i] = number(d, kind, peer, at + i);
            round8(chain ? sum : part, sent);
            for (int i = 0; i < 16; ++i) sum[i] = (chain ? part[i] : sum[i]) + sent[i];
          }
          round8(sum, sent);
          for (int i = 0; i < 16; ++i) want[at + i] = rounded(sent[i]);
        }
      }
    });
  }
  for (auto& t : crew) t.join();
  return want;
}

// Small steps: the chain ends at the rank with the narrow link; without one the tiles of a block start at all three.
Way small_way(int light, int width, int pieces, int col) {
  const int tiles = width / 512 / pieces, tile = col / 512 % tiles;
  return {light < 0 ? tile * 3 / tiles : (light + 2) % 3, true};
}

struct Rank : RankBase {
  char *wide = nullptr, *half = nullptr, *more = nullptr;  // inputs, never written
  char* out = nullptr;
};

bool setup(Rank& r, int rank, const Data& d) {
  void* p[4] = {};
  const size_t sizes[4] = {kMostNumbers * 4, kMostNumbers * 2, kMostNumbers * 2, kMostNumbers * 2};
  for (int i = 0; i < 4; ++i) CHECK_OK(onecat_vram_alloc(r.sess, sizes[i], &p[i]));
  r.wide = static_cast<char*>(p[0]); r.half = static_cast<char*>(p[1]); r.more = static_cast<char*>(p[2]); r.out = static_cast<char*>(p[3]);
  CHECK_OK(onecat_memcpy_h2d_async(r.wide, d.wide[rank].data(), sizes[0], r.st));
  CHECK_OK(onecat_memcpy_h2d_async(r.half, d.half[rank].data(), sizes[1], r.st));
  CHECK_OK(onecat_memcpy_h2d_async(r.more, d.more[rank].data(), sizes[2], r.st));
  CHECK_OK(onecat_stream_sync(r.st));
  return true;
}

OnecatCommSumDesc desc_of(const Rank& r, Kind kind, int rows, int width) {
  OnecatCommSumDesc d{};
  d.part = kind == kFp16InPlace ? r.out : r.wide;
  d.more = kind == kFp32AndFp16 ? r.more : nullptr;
  d.out = r.out;
  d.num_tokens = rows;
  d.hidden_size = width;
  d.part_fp32 = kind != kFp16InPlace;
  return d;
}

// The step's own part when it works in place, else numbers that must not survive.
bool prepare(Rank& r, Kind kind, int rows, int width) {
  CHECK_OK(onecat_memcpy_d2d_async(r.out, kind == kFp16InPlace ? r.half : r.more, static_cast<size_t>(rows) * width * 2, r.st));
  return true;
}

bool sum8(Rank& r, Kind kind, int rows, int width) {
  const OnecatCommSumDesc d = desc_of(r, kind, rows, width);
  CHECK_OK(onecat_comm_all_reduce_q8(r.comm, &d, r.st));
  return true;
}

// The rings that share the stages: 0 FP16 rounded once, 1 the fast one from FP32, 2 all in FP32 (from `half`, read as FP32).
bool ring(Rank& r, int which, int rows, int width) {
  const size_t numbers = static_cast<size_t>(rows) * width;
  if (which == 0) CHECK_OK(onecat_comm_all_reduce(r.comm, r.out, r.out, numbers, ONECAT_DTYPE_FP16, r.st));
  if (which == 1) CHECK_OK(onecat_comm_all_reduce_ex(r.comm, r.wide, r.out, numbers, ONECAT_DTYPE_FP16,
                                                     ONECAT_COMM_AR_FLAG_FAST_RING | ONECAT_COMM_AR_FLAG_FP32_TO_FP16, r.st));
  if (which == 2) CHECK_OK(onecat_comm_all_reduce(r.comm, r.wide, r.out, numbers / 2, ONECAT_DTYPE_FP32, r.st));
  return true;
}

WayOf way_of(int light, int rows, int width, bool engines) {
  const int pieces = onecat::comm::sum8_pieces(width);
  return [=](int row, int col) { return engines ? large_way(light, rows, row) : small_way(light, width, pieces, col); };
}

bool run_case(Rank (&ranks)[kRanks], const Data& d, Kind kind, int rows, int width, int light, bool recorded) {
  static uint64_t key = 1000;
  ++key;
  ranks[0].comm->p2p_group->light_rank = light;
  const bool engines = rows > 126 && !recorded;
  const std::vector<uint16_t> want = expected(d, kind, rows, width, way_of(light, rows, width, engines));
  std::vector<uint16_t> got[kRanks];
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    if (recorded) {
      CHECK_OK(onecat_graph_begin_capture(r.graphs, r.st));
      const bool fine = sum8(r, kind, rows, width);
      CHECK_OK(onecat_graph_end_capture(r.graphs, key, r.st));
      if (!fine) return false;
    }
    if (!prepare(r, kind, rows, width)) return false;
    if (recorded) CHECK_OK(onecat_graph_launch(r.graphs, key, r.st));
    else if (!sum8(r, kind, rows, width)) return false;
    got[i].resize(want.size());
    CHECK_OK(onecat_memcpy_d2h_async(got[i].data(), r.out, want.size() * 2, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    return true;
  });
  if (!ok) return false;
  int wrong = 0;
  for (auto& g : got) {
    for (int row = 0; row < rows; ++row) {
      const size_t at = static_cast<size_t>(row) * width;
      wrong += std::memcmp(&want[at], &g[at], static_cast<size_t>(width) * 2) != 0;
    }
  }
  // What the rounding costs against the exact sum.
  double off = 0.0, all = 0.0;
  for (size_t k = 0; k < want.size(); ++k) {
    const double exact = static_cast<double>(number(d, kind, 0, k)) + number(d, kind, 1, k) + number(d, kind, 2, k);
    const double size = std::pow(10.0, static_cast<double>(k / 512 % 7) - 5.0);
    off += std::pow((value(want[k]) - exact) / size, 2);
    all += std::pow(exact / size, 2);
  }
  std::printf("[%s] %4d rows of %4d, %-13s %s, rank with the narrow link: %2d | wrong rows %d, error of the sum %.2f %%\n", wrong == 0 ? "PASS" : "FAIL",
              rows, width, kKindNames[kind], engines ? "copy engines" : (recorded ? "recorded    " : "small kernel"), light, wrong,
              100.0 * std::sqrt(off / all));
  return wrong == 0;
}

// Not a number stays one on every rank, and nobody waits for ever.
bool run_not_finite(Rank (&ranks)[kRanks], Kind kind, int rows, int width) {
  ranks[0].comm->p2p_group->light_rank = -1;
  std::vector<uint16_t> got[kRanks];
  const size_t last = static_cast<size_t>(rows) * width - 1;
  const bool wide = kind != kFp16InPlace;
  const uint32_t inf = wide ? 0x7F800000u : 0x7C00u, nan = wide ? 0x7FFFFFFFu : 0x7FFFu;
  const size_t bytes = wide ? 4 : 2;
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    if (!prepare(r, kind, rows, width)) return false;
    char* const part = wide ? r.wide : r.out;
    if (i == 1) CHECK_OK(onecat_memcpy_h2d_async(part + 100 * bytes, &nan, bytes, r.st));
    if (i == 2) CHECK_OK(onecat_memcpy_h2d_async(part + last * bytes, &inf, bytes, r.st));
    if (!sum8(r, kind, rows, width)) return false;
    got[i].resize(last + 1);
    CHECK_OK(onecat_memcpy_d2h_async(got[i].data(), r.out, (last + 1) * 2, r.st));
    CHECK_OK(onecat_stream_sync(r.st));
    return true;
  });
  bool good = ok;
  for (auto& g : got) good = good && std::isnan(value(g[100])) && std::isnan(value(g.back())) && !std::isnan(value(g[200]));
  std::printf("[%s] %4d rows with a NaN and an infinite number, %s\n", good ? "PASS" : "FAIL", rows, kKindNames[kind]);
  return good;
}

// Steps of all kinds one behind the other as fast as they launch: sums in 8 bits, launched or recorded, and the three rings. With 0 for
// `most_small` all of them are large, as while a prompt is read.
bool run_mix(Rank (&ranks)[kRanks], const Data& d, int count, int most_small, int width, uint32_t seed, int light) {
  struct Step { Kind kind; int rows; int how; };  // how 0: launched, 1: recorded, 2 to 4: rings
  std::mt19937 rng(seed);
  ranks[0].comm->p2p_group->light_rank = light;
  std::vector<Step> steps;
  for (int k = 0; k < count; ++k) {
    const int how = static_cast<int>(rng() % 5), large = 127 + static_cast<int>(rng() % 60);
    if (most_small == 0) {
      steps.push_back({static_cast<Kind>(rng() % 3), large, how == 1 ? 0 : how});
    } else {
      const int small = 1 + static_cast<int>(rng() % most_small);
      steps.push_back({static_cast<Kind>(rng() % 3), how == 0 && rng() % 2 == 0 ? large : small, how});
    }
  }
  const size_t slot = static_cast<size_t>(190) * width * 2;
  std::vector<uint16_t> got[kRanks];
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    void* keep = nullptr;
    CHECK_OK(onecat_vram_alloc(r.sess, slot * steps.size(), &keep));
    for (size_t k = 0; k < steps.size(); ++k) {
      if (steps[k].how != 1) continue;
      CHECK_OK(onecat_graph_begin_capture(r.graphs, r.st));
      const bool fine = sum8(r, steps[k].kind, steps[k].rows, width);
      CHECK_OK(onecat_graph_end_capture(r.graphs, 5000 + seed * 1000 + k, r.st));
      if (!fine) return false;
    }
    for (size_t k = 0; k < steps.size(); ++k) {
      const Step& s = steps[k];
      if (!prepare(r, s.how == 2 ? kFp16InPlace : s.kind, s.rows, width)) return false;
      if (s.how == 1) CHECK_OK(onecat_graph_launch(r.graphs, 5000 + seed * 1000 + k, r.st));
      else if (!(s.how == 0 ? sum8(r, s.kind, s.rows, width) : ring(r, s.how - 2, s.rows, width))) return false;
      CHECK_OK(onecat_memcpy_d2d_async(static_cast<char*>(keep) + k * slot, r.out, static_cast<size_t>(s.rows) * width * 2, r.st));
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
    const size_t at = k * slot / 2, bytes = static_cast<size_t>(s.rows) * width * 2;
    for (int i = 1; i < kRanks; ++i) differ += std::memcmp(&got[0][at], &got[i][at], bytes) != 0;
    if (s.how >= 2) continue;
    const std::vector<uint16_t> want = expected(d, s.kind, s.rows, width, way_of(light, s.rows, width, s.how == 0 && s.rows > 126));
    wrong += std::memcmp(&got[0][at], want.data(), bytes) != 0;
  }
  std::printf("[%s] %d steps of %s rows of %d without a sync, two in five in 8 bits, the others in the rings, rank with the narrow link: %2d | "
              "%d wrong, %d differ between ranks\n",
              wrong + differ == 0 ? "PASS" : "FAIL", count, most_small == 0 ? "127 to 186" : "1 to 186", width, light, wrong, differ);
  return wrong + differ == 0;
}

// Fills a card. One block in eight leaves early, the others stay ten times as long.
__global__ void busy_kernel(long long cycles) {
  const long long since = clock64(), stay = blockIdx.x % 8u == 0u ? cycles : 10 * cycles;
  while (clock64() - since < stay) {
  }
}

// Other work holds most of the card when a step begins, so some of its blocks start long after its first ones are done.
bool run_late(Rank (&ranks)[kRanks], const Data& d, int rows, int width, int light, long long cycles) {
  ranks[0].comm->p2p_group->light_rank = light;
  constexpr int kSteps = 6;  // in turn in 8 bits and in the FP32 ring, without a sync between them
  const size_t n = static_cast<size_t>(rows) * width;
  std::vector<uint16_t> got[kRanks];
  const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
    OnecatStream other = nullptr;
    void* keep = nullptr;
    int sms = 0;
    CHECK_OK(onecat_stream_create(r.sess, 0, &other));
    CHECK_OK(onecat_vram_alloc(r.sess, kSteps * n * 2, &keep));
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, r.comm->device_id) != cudaSuccess) return false;
    for (int k = 0; k < kSteps; ++k) {
      busy_kernel<<<2 * sms, 1024, 0, onecat::detail::unwrap_stream(other)>>>(cycles);
      std::this_thread::sleep_for(std::chrono::microseconds(60));
      if (!prepare(r, kFp32AndFp16, rows, width) || !(k % 2 == 0 ? sum8(r, kFp32AndFp16, rows, width) : ring(r, 2, rows, width))) return false;
      CHECK_OK(onecat_memcpy_d2d_async(static_cast<char*>(keep) + k * n * 2, r.out, n * 2, r.st));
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
  const std::vector<uint16_t> want = expected(d, kFp32AndFp16, rows, width, way_of(light, rows, width, false));
  int wrong = 0;
  for (int k = 0; k < kSteps; k += 2) wrong += std::memcmp(&got[0][k * n], want.data(), n * 2) != 0;
  const bool agree = got[0] == got[1] && got[0] == got[2];
  std::printf("[%s] %4d rows, some of which start late, rank with the narrow link: %2d | %d of %d steps wrong, ranks agree: %s\n",
              wrong == 0 && agree ? "PASS" : "FAIL", rows, light, wrong, kSteps / 2, agree ? "yes" : "NO");
  return wrong == 0 && agree;
}

// Time of one sum, the slowest rank, middle of five passes: the rings of today, then 8 bits with a row in 1, 2, 5 or 10 blocks.
bool run_speed(Rank (&ranks)[kRanks], int rows, int rounds) {
  constexpr int kWidth = 5120, kWays = 8;
  static uint64_t key = 100000;
  key += kWays;
  std::vector<double> us[kWays];
  for (int pass = 0; pass < 5; ++pass) {
    double worst[kWays][kRanks] = {};
    const bool ok = on_ranks(ranks, [&](Rank& r, int i) {
      for (int way = 0; way < kWays; ++way) {
        const int pieces[4] = {1, 2, 5, 10};
        auto once = [&]() -> bool {
          if (way < 2) return ring(r, way, rows, kWidth);
          const Kind kind = way < 6 ? kFp16InPlace : (way == 6 ? kFp32 : kFp32AndFp16);
          const OnecatCommSumDesc d = desc_of(r, kind, rows, kWidth);
          CHECK_OK(onecat::comm::p2p_all_reduce_q8(r.comm, d, way < 6 ? pieces[way - 2] : 2, r.st));
          return true;
        };
        const bool graph = rows <= 126;
        if (graph && pass == 0) {
          CHECK_OK(onecat_graph_begin_capture(r.graphs, r.st));
          bool fine = true;
          for (int k = 0; k < 16; ++k) fine = fine && once();
          CHECK_OK(onecat_graph_end_capture(r.graphs, key + way, r.st));
          if (!fine) return false;
        }
        if (!prepare(r, kFp16InPlace, rows, kWidth)) return false;
        CHECK_OK(onecat_comm_barrier(r.comm, r.st));
        CHECK_OK(onecat_stream_sync(r.st));
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < rounds; ++k) {
          if (graph) CHECK_OK(onecat_graph_launch(r.graphs, key + way, r.st));
          else if (!once()) return false;
        }
        CHECK_OK(onecat_stream_sync(r.st));
        worst[way][i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / rounds / (graph ? 16 : 1);
      }
      return true;
    });
    if (!ok) return false;
    for (int way = 0; way < kWays; ++way) us[way].push_back(*std::max_element(worst[way], worst[way] + kRanks));
  }
  std::printf("%5d", rows);
  for (auto& u : us) {
    std::sort(u.begin(), u.end());
    std::printf(" %8.1f", u[2]);
  }
  std::printf("\n");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // a step that loses blocks never ends: what was printed before has to be seen
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 0, only = argc > 2 ? std::atoi(argv[2]) : 0;
  const auto wanted = [&](int part) { return only == 0 || only == part; };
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
  const Data data = make_data(5u);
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
  // Only sums of whole tiles between these ranks, and nothing that is not aligned.
  OnecatCommSumDesc bad = desc_of(ranks[0], kFp32, 1, 5120);
  ok = onecat_comm_has_q8_sums(comms[0], 5120) && !onecat_comm_has_q8_sums(comms[0], 5000) && !onecat_comm_has_q8_sums(nullptr, 5120);
  bad.out = ranks[0].out + 2;
  ok = ok && onecat_comm_all_reduce_q8(comms[0], &bad, ranks[0].st) == ONECAT_ERR_UNSUPPORTED;
  bad.out = ranks[0].wide;
  ok = ok && onecat_comm_all_reduce_q8(comms[0], &bad, ranks[0].st) == ONECAT_ERR_INVALID_ARG;
  std::printf("[%s] sums that do not fit are refused\n", ok ? "PASS" : "FAIL");
  for (const int light : {-1, 0, 1, 2}) {
    if (!wanted(light + 2)) continue;
    for (const int width : {5120, 1536, 512}) {
      for (const Kind kind : {kFp16InPlace, kFp32, kFp32AndFp16}) {
        for (const int rows : {1, 6, most_small}) ok = run_case(ranks, data, kind, rows, width, light, false) && ok;
        for (const int rows : {9, 300}) ok = run_case(ranks, data, kind, rows, width, light, true) && ok;
        for (const int rows : {127, width == 5120 ? 515 : 200}) ok = run_case(ranks, data, kind, rows, width, light, false) && ok;
      }
    }
  }
  for (uint32_t seed = 1; seed <= 6 && wanted(5); ++seed) {
    ok = run_mix(ranks, data, 40, std::min(most_small, 48), seed % 3 == 0 ? 1536 : 5120, seed, static_cast<int>(seed % 4) - 1) && ok;
    ok = run_mix(ranks, data, 24, 0, seed % 3 == 0 ? 1536 : 5120, 100 + seed, static_cast<int>(seed % 4) - 1) && ok;
  }
  if (wanted(6)) {
    for (const int light : {-1, found}) ok = run_late(ranks, data, most_small, 5120, light, 200000) && ok;
    for (const Kind kind : {kFp16InPlace, kFp32, kFp32AndFp16}) {
      for (const int rows : {3, 200}) ok = run_not_finite(ranks, kind, rows, 5120) && ok;
    }
  }
  if (rounds > 0) {
    ranks[0].comm->p2p_group->light_rank = found;
    std::printf("us per sum of rows of 5,120: 16 bits rounded once, 16 bits fast from FP32, 8 bits with a row in 1 / 2 / 5 / 10 blocks,\n"
                "8 bits from FP32, 8 bits from FP32 + FP16\n rows    exact     fast        1        2        5       10     FP32   + FP16\n");
    for (const int rows : {1, 4, 5, 6, 8, 12, 18, 24, 48, 96}) ok = run_speed(ranks, rows, rounds) && ok;
    for (const int rows : {256, 512, 1024}) ok = run_speed(ranks, rows, std::max(1, rounds / 4)) && ok;
  }
  std::printf("%s\n", ok ? "all passed" : "FAILED");
  std::fflush(stdout);
  std::_Exit(ok ? 0 : 1);
}
