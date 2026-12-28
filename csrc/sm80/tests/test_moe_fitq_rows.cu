// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 2.0 MoE: large steps, which keep the results of down in 16 bits, against the
// same tokens in small steps, which test_moe_fitq_reference checks against host code. Popular and
// rare experts give blocks of every number of rows, and some assignments lead nowhere. And small steps
// that add rows of another stream to their output. In the sizes of GLM-5.4 and of DeepSeek-V4.1.

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kDistinct = 40, kMaxRows = 500, kSmall = 64;
constexpr int kCodes[] = {7, 8, 9, 3, 4};           // fq2, fq2p5, fq3, fq3p5, fq4
constexpr int kTileBytes[] = {64, 80, 96, 112, 128};  // of 256 weights

void ok(bool good, const char* what) {
  if (good) return;
  std::fprintf(stderr, "FAIL %s (%s)\n", what, onecat_last_error());
  std::exit(1);
}

struct Pool {
  std::vector<void*> all;
  ~Pool() {
    for (void* p : all) cudaFree(p);
  }
  template <class T>
  T* gpu(size_t n) {
    void* p = nullptr;
    ok(cudaMalloc(&p, n * sizeof(T)) == cudaSuccess, "cudaMalloc");
    all.push_back(p);
    return static_cast<T*>(p);
  }
  template <class T>
  T* upload(const std::vector<T>& src) {
    T* const dst = gpu<T>(src.size());
    ok(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaStreamSynchronize(nullptr) == cudaSuccess, "upload");
    return dst;
  }
};

uint64_t state = 88172645463325252ull;
uint64_t rnd() {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state;
}

std::vector<half> scales(size_t n) {
  std::vector<half> v(n);
  for (half& x : v) {
    const uint64_t u = rnd();
    x = __float2half(((u & 1) ? 1.0f : -1.0f) * (0.5f + static_cast<float>(u >> 8 & 4095) / 4096.0f));
  }
  return v;
}

struct Model {
  int hidden, top, experts;
  float limit;  // of SwiGLU
  std::vector<int> widths;
};

// Pointers to the matrices of `kDistinct` random experts. In a model with more, each has several numbers.
const int64_t* random_layer(Pool& pool, const Model& m, int inter, bool one_turn) {
  const int kH = m.hidden;
  std::vector<int64_t> p(m.experts * 9);
  const half *in = pool.upload(scales(kH)), *down_in = pool.upload(scales(size_t(kDistinct) * inter));
  const half* mid = pool.upload(scales(size_t(kDistinct) * inter * 2));
  std::vector<half> down_out = scales(size_t(kDistinct) * kH);
  for (size_t i = kH; one_turn && i < down_out.size(); ++i) {
    const auto size = static_cast<uint16_t>(__half_as_ushort(down_out[i]) & 0x7FFF);
    down_out[i] = __ushort_as_half(size | (__half_as_ushort(down_out[i % kH]) & 0x8000));
  }
  const half* out = pool.upload(down_out);
  for (int e = 0; e < kDistinct; ++e) {
    const int kinds[3] = {e % 5, e % 5, static_cast<int>(rnd() % 5)};
    for (int proj = 0; proj < 3; ++proj) {
      std::vector<uint64_t> bits(size_t(kH) * inter / 256 * kTileBytes[kinds[proj]] / 8);
      for (uint64_t& b : bits) b = rnd();
      int64_t* const at = &p[e * 9 + proj * 3];
      at[0] = reinterpret_cast<int64_t>(pool.upload(bits)) | int64_t{kCodes[kinds[proj]]} << 56;
      at[1] = reinterpret_cast<int64_t>(proj < 2 ? in : down_in + size_t(e) * inter);
      at[2] = reinterpret_cast<int64_t>(proj < 2 ? mid + size_t(e * 2 + proj) * inter : out + size_t(e) * kH);
    }
  }
  for (size_t i = kDistinct * 9; i < p.size(); ++i) p[i] = p[i - kDistinct * 9];
  return pool.upload(p);
}

void check(const Model& m, OnecatSession sess, OnecatStream stream, OnecatStream side, OnecatEvent there) {
  const int kH = m.hidden, kTop = m.top, kExperts = m.experts;
  bool seen[9] = {};  // blocks with so many groups of 8 rows
  for (const int inter : m.widths) {
    for (const bool one_turn : {false, true}) {
      Pool pool;
      const int64_t* const layer = random_layer(pool, m, inter, one_turn);
      const half* const x = pool.upload(scales(size_t(kMaxRows) * kH));
      size_t bytes = 0;
      ok(onecat_moe_fitq_workspace_bytes(kMaxRows, kH, inter, kTop, kExperts, 10, true, &bytes) == ONECAT_OK, "workspace");
      constexpr size_t kGuard = 4096;  // behind the workspace, never written
      auto* const workspace = pool.gpu<uint8_t>(bytes + kGuard);
      auto* const out = pool.gpu<float>(size_t(kMaxRows) * kH);
      auto* const busy = pool.gpu<uint8_t>(size_t{256} << 20);
      auto* const late = pool.gpu<float>(size_t(kSmall) * kH);
      for (const int rows : {65, 130, 333, kMaxRows}) {
        std::vector<int32_t> ids(rows * kTop);
        std::vector<float> weights(rows * kTop);
        std::vector<int> load(kExperts);
        for (int i = 0; i < rows * kTop; ++i) {
          const double u = static_cast<double>(rnd() % 100000) / 100000.0;
          ids[i] = rnd() % 16 == 0 ? (rnd() % 2 == 0 ? -1 : kExperts) : static_cast<int32_t>(u * u * kExperts);
          weights[i] = static_cast<float>(1 + rnd() % 1000) / 3000.0f;
          if (ids[i] >= 0 && ids[i] < kExperts) ++load[ids[i]];
        }
        for (int n : load) {
          for (; n > 0; n -= 64) seen[(std::min(n, 64) + 7) / 8] = true;
        }
        const int32_t* d_ids = pool.upload(ids);
        const float* const d_weights = pool.upload(weights);
        const auto run = [&](int first, int count, bool flag, OnecatDtype dtype, const float* addend = nullptr) {
          ok(cudaMemset(workspace, 0xAB, bytes + kGuard) == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess, "clear");
          OnecatMoeFitqDesc d{};
          d.hidden_states = x + size_t(first) * kH;
          d.topk_ids = d_ids + first * kTop;
          d.topk_weights = d_weights + first * kTop;
          d.packed_ptrs = layer;
          d.output = out;
          d.workspace = workspace;
          d.workspace_bytes = bytes;
          d.num_tokens = count;
          d.num_global_experts = d.num_local_experts = kExperts;
          d.top_k = kTop;
          d.hidden_size = kH;
          d.intermediate_size = inter;
          d.gate_code = d.up_code = d.down_code = 10;
          d.gate_unit = d.up_unit = d.down_unit = 0.03125f;
          d.swiglu_limit = m.limit;
          d.rot_in_gu = 128;
          d.input_dtype = ONECAT_DTYPE_FP16;
          d.output_dtype = dtype;
          d.is_decode = count <= kSmall;
          d.shared_gu_suh = true;
          d.shared_down_signs = flag;
          d.addend = addend;
          if (addend != nullptr && count > kSmall) {
            ok(onecat_moe_fitq_forward(sess, &d, stream) == ONECAT_ERR_INVALID_ARG, "a large step took added rows");
            return std::vector<uint8_t>{};
          }
          if (addend != nullptr) {  // it comes on the other stream, late
            constexpr size_t kLong = size_t{256} << 20;
            const size_t size = size_t(count) * kH * sizeof(float);
            d.addend = late;
            d.addend_ready = there;
            ok(onecat_memset_async(late, 0x7F, size, side) == ONECAT_OK, "memset");
            for (int i = 0; i < 20; ++i) ok(onecat_memset_async(busy, i, kLong, side) == ONECAT_OK, "memset");
            ok(onecat_memcpy_d2d_async(late, addend, size, side) == ONECAT_OK &&
                   onecat_event_record(there, side) == ONECAT_OK, "copy");
          }
          ok(onecat_moe_fitq_forward(sess, &d, stream) == ONECAT_OK, "forward");
          ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
          std::vector<uint8_t> guard(kGuard);
          ok(cudaMemcpy(guard.data(), workspace + bytes, kGuard, cudaMemcpyDeviceToHost) == cudaSuccess, "guard");
          ok(std::all_of(guard.begin(), guard.end(), [](uint8_t b) { return b == 0xAB; }), "writes behind the workspace");
          std::vector<uint8_t> got(size_t(count) * kH * (dtype == ONECAT_DTYPE_FP32 ? 4 : 2));
          ok(cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "download");
          return got;
        };
        const auto small_steps = [&] {
          std::vector<uint8_t> all;
          for (int at = 0; at < rows; at += kSmall) {
            const auto part = run(at, std::min(kSmall, rows - at), false, ONECAT_DTYPE_FP32);
            ok(part == run(at, std::min(kSmall, rows - at), false, ONECAT_DTYPE_FP32), "a second run of a small step gives other bits");
            all.insert(all.end(), part.begin(), part.end());
          }
          return all;
        };
        const std::vector<uint8_t> want_bytes = small_steps();
        for (const int count : {3, 11, kSmall}) {
          std::vector<float> more(size_t(count) * kH);
          for (float& v : more) v = static_cast<float>(rnd() % 100003) / 30001.0f - 1.0f;
          const float* const added = pool.upload(more);
          // The same as adding them to the output afterwards, bit for bit.
          const auto sums = run(0, count, false, ONECAT_DTYPE_FP32, added), alone = run(0, count, false, ONECAT_DTYPE_FP32);
          const auto sums16 = run(0, count, false, ONECAT_DTYPE_FP16, added), alone16 = run(0, count, false, ONECAT_DTYPE_FP16);
          const auto* const a = reinterpret_cast<const float*>(sums.data());
          const auto* const b = reinterpret_cast<const float*>(alone.data());
          const auto* const a16 = reinterpret_cast<const half*>(sums16.data());
          const auto* const b16 = reinterpret_cast<const half*>(alone16.data());
          size_t wrong = 0;
          for (size_t i = 0; i < more.size(); ++i) {
            wrong += a[i] != b[i] + more[i];
            wrong += __half_as_ushort(a16[i]) != __half_as_ushort(__float2half_rn(__half2float(b16[i]) + more[i]));
          }
          ok(wrong == 0, "the added rows are not in the output");
        }
        run(0, rows, one_turn, ONECAT_DTYPE_FP32, late);
        const auto got_bytes = run(0, rows, one_turn, ONECAT_DTYPE_FP32);
        ok(got_bytes == run(0, rows, one_turn, ONECAT_DTYPE_FP32), "a second run gives other bits");
        const auto* const want = reinterpret_cast<const float*>(want_bytes.data());
        const auto* const got = reinterpret_cast<const float*>(got_bytes.data());
        const auto halves = run(0, rows, one_turn, ONECAT_DTYPE_FP16);
        const auto distance = [&](const float* a, const float* b, double* worst) {
          double all = 0, all_size = 0;
          for (int r = 0; r < rows; ++r) {
            double error = 0, size = 0;
            for (size_t i = size_t(r) * kH; i < size_t(r + 1) * kH; ++i) {
              const double diff = double(a[i]) - b[i];
              error += diff * diff;
              size += double(b[i]) * b[i];
            }
            *worst = std::max(*worst, size > 0 ? std::sqrt(error / size) : (error > 0 ? 1.0 : 0.0));
            all += error;
            all_size += size;
          }
          return std::sqrt(all / all_size);
        };
        if (kExperts > kDistinct) {  // the same experts under their lowest numbers
          for (int32_t& id : ids) id = id < kExperts && id >= 0 ? id % kDistinct : id;
          const int32_t* const numbers = d_ids;
          d_ids = pool.upload(ids);
          const auto low = small_steps();
          d_ids = numbers;
          double worst = 0;
          const double error = distance(reinterpret_cast<const float*>(low.data()), want, &worst);
          ok(error < 1e-6 && worst < 1e-5, "an expert gives something else under a high number");
        }
        double worst = 0, other_worst = 0, other = 0;
        const double error = distance(got, want, &worst);
        if (one_turn) {  // the general sum on the same experts
          const auto general = run(0, rows, false, ONECAT_DTYPE_FP32);
          other = distance(reinterpret_cast<const float*>(general.data()), got, &other_worst);
        }
        size_t rounded = 0;
        for (size_t i = 0; i < size_t(rows) * kH; ++i) {
          const uint16_t h = __half_as_ushort(__float2half_rn(got[i]));
          rounded += std::memcmp(&h, &halves[2 * i], 2) != 0;
        }
        std::printf("width %d x %d, %s signs, %3d rows: error %.4f %%, worst row %.4f %%, one turn against %d %.1e, "
                    "%zu FP16 results wrong\n", kH, inter, one_turn ? "shared" : "own   ", rows, 100 * error, 100 * worst, kTop,
                    other_worst, rounded);
        ok(error < 1e-3 && worst < 2e-3, "too far from the small steps");
        ok(other < 1e-6 && other_worst < 1e-5, "one turn gives something else than one per expert");
        ok(rounded == 0, "FP16 results are not the rounded FP32 ones");
      }
    }
  }
  for (int g = 1; g <= 8; ++g) ok(seen[g], "a number of rows per block was never tested");
}

}  // namespace

int main() {
  OnecatSession sess{};
  OnecatStream stream{}, side{};
  OnecatEvent there{};
  ok(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  ok(onecat_stream_create(sess, 0, &stream) == ONECAT_OK && onecat_stream_create(sess, 0, &side) == ONECAT_OK, "stream");
  ok(onecat_event_create(sess, false, &there) == ONECAT_OK, "event");
  check({6144, 8, kDistinct, 0.0f, {512, 640, 768}}, sess, stream, side, there);
  check({5120, 6, 384, 10.0f, {768}}, sess, stream, side, there);
  onecat_event_destroy(there);
  std::puts("PASS");
  return 0;
}
