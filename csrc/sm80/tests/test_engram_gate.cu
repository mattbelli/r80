// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Engram gate over 1 and 3 cards that each hold a slice of the [4 keys | value]
// columns, against the formula in FP64. The exchange is summed here on the host as FP32, the way
// the cards do it; the FP16 value pairs in it must keep their bits.

#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kH = 5120, kCols = 5 * kH;
constexpr float kEps = 1e-20f;

void ok(bool good, const char* what) {
  if (good) return;
  std::fprintf(stderr, "FAIL %s (%s)\n", what, onecat_last_error());
  std::exit(1);
}

template <class T>
T* upload(const std::vector<T>& src) {
  T* p = nullptr;
  ok(cudaMalloc(&p, src.size() * sizeof(T)) == cudaSuccess, "cudaMalloc");
  ok(cudaMemcpy(p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaStreamSynchronize(nullptr) == cudaSuccess, "upload");
  return p;
}

template <class T>
std::vector<T> download(const T* p, size_t n) {
  std::vector<T> v(n);
  ok(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess, "download");
  return v;
}

uint64_t state = 88172645463325252ull;
float uniform() {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return static_cast<float>(state >> 40) / 8388608.0f - 1.0f;
}

std::vector<float> randoms(size_t n, float scale) {
  std::vector<float> v(n);
  for (auto& x : v) x = uniform() * scale;
  return v;
}

}  // namespace

int main() {
  OnecatSession sess{};
  OnecatStream stream{};
  ok(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  ok(onecat_stream_create(sess, 0, &stream) == ONECAT_OK, "stream");
  const std::vector<float> q = randoms(4 * kH, 1.5f), k = randoms(4 * kH, 1.5f);
  const float *dq = upload(q), *dk = upload(k);

  for (const int rows : {1, 6, 300}) {
    const std::vector<float> h = randoms(static_cast<size_t>(rows) * 4 * kH, 3.0f);
    std::vector<half> kv(static_cast<size_t>(rows) * kCols);
    for (size_t i = 0; i < kv.size(); ++i) {
      // Every key leans towards its hidden state, so that the gates differ; some values are zero
      // or the smallest FP16 number, which a sum that flushes small numbers would lose.
      const size_t tok = i / kCols, col = i % kCols;
      float x = uniform();
      if (col < 4 * kH) x += 0.2f * static_cast<float>(tok % 3) * h[tok * 4 * kH + col] * q[col] * k[col];
      kv[i] = __float2half(x);
      if (col >= 4 * kH && col % 7 == 0) kv[i] = __ushort_as_half(col % 21 == 0 ? 0x0001 : 0x0000);
    }
    std::vector<float> got[2];
    int run = 0;
    for (const int cards : {1, 3}) {
      const int local = (kCols / 32 + cards - 1) / cards * 32;
      const size_t words = static_cast<size_t>(rows) * (16 + kH / 2);
      std::vector<float> sum(words, 0.0f);
      float* const hidden = upload(h);
      OnecatNgramGateDesc d{};
      d.q_weight_fp32 = dq;
      d.k_weight_fp32 = dk;
      d.hidden_inout_fp32 = hidden;
      d.num_tokens = rows;
      d.hidden_size = kH;
      d.local_cols = local;
      d.eps = kEps;
      for (int c = 0; c < cards; ++c) {
        std::vector<half> mine(static_cast<size_t>(rows) * local, __float2half(0.0f));
        for (int t = 0; t < rows; ++t)
          for (int i = 0; i < local && c * local + i < kCols; ++i)
            mine[static_cast<size_t>(t) * local + i] = kv[static_cast<size_t>(t) * kCols + c * local + i];
        half* const dkv = upload(mine);
        float* const ex = upload(std::vector<float>(words, NAN));
        d.key = dkv;
        d.out_gated = ex;
        d.first_col = c * local;
        ok(onecat_ngram_embed_gate_sums_fp32(&d, stream) == ONECAT_OK, "sums");
        ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
        const std::vector<float> part = download(ex, words);
        for (size_t i = 0; i < words; ++i) sum[i] = c == 0 ? part[i] : sum[i] + part[i];
        cudaFree(dkv);
        cudaFree(ex);
      }
      const auto* value = reinterpret_cast<const half*>(sum.data() + static_cast<size_t>(rows) * 16);
      for (int t = 0; t < rows; ++t)
        for (int i = 0; i < kH; ++i)
          ok(std::memcmp(&value[static_cast<size_t>(t) * kH + i],
                         &kv[static_cast<size_t>(t) * kCols + 4 * kH + i], 2) == 0, "value bits");
      float* const ex = upload(sum);
      d.key = ex;
      ok(onecat_ngram_embed_gate_fp32(&d, stream) == ONECAT_OK, "gate");
      ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
      got[run++] = download(hidden, h.size());
      cudaFree(ex);
      cudaFree(hidden);
    }
    double worst = 0.0, low = 1.0, high = 0.0;
    for (int t = 0; t < rows; ++t) {
      for (int s = 0; s < 4; ++s) {
        const float* const hr = &h[(static_cast<size_t>(t) * 4 + s) * kH];
        const half* const key = &kv[static_cast<size_t>(t) * kCols + s * kH];
        double dot = 0.0, hh = 0.0, kk = 0.0;
        for (int i = 0; i < kH; ++i) {
          const double x = __half2float(key[i]);
          dot += double(hr[i]) * q[s * kH + i] * k[s * kH + i] * x;
          hh += double(hr[i]) * hr[i];
          kk += x * x;
        }
        const double z = dot / std::sqrt(hh / kH + kEps) / std::sqrt(kk / kH + kEps) / std::sqrt(double(kH));
        const double gate = 1.0 / (1.0 + std::exp(-std::copysign(std::sqrt(std::fmax(std::fabs(z), 1e-6)), z)));
        low = std::fmin(low, gate);
        high = std::fmax(high, gate);
        for (int i = 0; i < kH; ++i) {
          const double want = hr[i] + gate * __half2float(kv[static_cast<size_t>(t) * kCols + 4 * kH + i]);
          for (const auto& g : got)
            worst = std::fmax(worst, std::fabs(g[(static_cast<size_t>(t) * 4 + s) * kH + i] - want));
        }
      }
    }
    std::printf("%3d rows: gates %.3f to %.3f, largest error %.2e\n", rows, low, high, worst);
    ok(worst < 2e-6 && high - low > (rows > 1 ? 0.1 : -1.0), "error");
  }
  std::printf("PASS\n");
  return 0;
}
