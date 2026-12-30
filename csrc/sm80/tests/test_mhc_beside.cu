// SPDX-License-Identifier: Apache-2.0
// onecat_hc_transition_fp32 against its two halves: streams on one stream, mixes on another one beside it.
// Every output has to be the same bit for bit, for every number of rows, over a chain of transitions.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include "onecat/runtime.h"
#include "onecat/ops_mhc_beside.h"

namespace {
constexpr int H = 5120, kMax = ONECAT_HC_BESIDE_MAX_TOKENS, kChain = 6;
void ok(bool good, const char* what) {
  if (!good) { std::printf("FAILED: %s: %s\n", what, onecat_last_error()); std::exit(1); }
}
template <class T> T* gpu(size_t n) {
  void* p = nullptr;
  ok(cudaMalloc(&p, n * sizeof(T)) == cudaSuccess && cudaMemset(p, 0, n * sizeof(T)) == cudaSuccess, "malloc");
  return static_cast<T*>(p);
}
struct State {
  float *hidden = gpu<float>(size_t(kMax) * 4 * H), *pre[2] = {gpu<float>(kMax * 4), gpu<float>(kMax * 4)},
        *post = gpu<float>(kMax * 4), *comb = gpu<float>(kMax * 16), *cbuf = gpu<float>(size_t(kMax) * H),
        *ws = gpu<float>(size_t(kMax) * 26 * 160 + kMax * 4);
  __half* out = gpu<__half>(size_t(kMax) * H);
};
}  // namespace

int main() {
  OnecatSession sess{};
  OnecatStream stream{}, lane{};
  OnecatEvent ready{}, mixed{};
  ok(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  ok(onecat_stream_create(sess, 0, &stream) == ONECAT_OK && onecat_stream_create(sess, true, &lane) == ONECAT_OK, "stream");
  ok(onecat_event_create(sess, 0, &ready) == ONECAT_OK && onecat_event_create(sess, 0, &mixed) == ONECAT_OK, "event");
  std::mt19937 rng(20261230);
  std::normal_distribution<float> n01(0.0f, 1.0f);
  const auto fill = [&](auto* dst, size_t n, float scale) {
    using T = std::remove_reference_t<decltype(*dst)>;
    std::vector<T> v(n);
    for (auto& x : v) {
      if constexpr (sizeof(T) == 2) x = __float2half(n01(rng) * scale); else x = n01(rng) * scale;
    }
    ok(cudaMemcpy(dst, v.data(), n * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess, "copy");
  };
  auto* block16 = gpu<__half>(size_t(kMax) * H); auto* block32 = gpu<float>(size_t(kMax) * H);
  auto* norm = gpu<__half>(H); auto* fn = gpu<__half>(size_t(24) * 4 * H);
  auto* scale = gpu<float>(3); auto* base = gpu<float>(24);
  fill(block16, size_t(kMax) * H, 0.4f); fill(block32, size_t(kMax) * H, 0.4f);
  fill(norm, H, 0.7f); fill(fn, size_t(24) * 4 * H, 0.02f); fill(scale, 3, 0.8f); fill(base, 24, 1.5f);
  State a, b;
  int checked = 0, wrong = 0;
  for (const int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 31, 32, 33, 40, 56, 63, 64}) {
    for (const bool fp32 : {false, true}) {
      fill(a.hidden, size_t(kMax) * 4 * H, 1.0f); fill(a.pre[0], kMax * 4, 0.5f); fill(a.post, kMax * 4, 0.5f); fill(a.comb, kMax * 16, 0.3f);
      cudaMemcpy(b.hidden, a.hidden, size_t(kMax) * 4 * H * 4, cudaMemcpyDeviceToDevice);
      cudaMemcpy(b.pre[0], a.pre[0], kMax * 16, cudaMemcpyDeviceToDevice);
      cudaMemcpy(b.post, a.post, kMax * 16, cudaMemcpyDeviceToDevice);
      cudaMemcpy(b.comb, a.comb, kMax * 64, cudaMemcpyDeviceToDevice);
      bool open = false;
      for (int k = 0; k < kChain; ++k) {
        const auto desc = [&](State& s) {
          OnecatHcTransitionDesc d{};
          d.prev_block_out = fp32 ? static_cast<const void*>(block32) : block16;
          d.hidden_inout_fp32 = s.hidden; d.prev_post_fp32 = s.post; d.prev_comb_fp32 = s.comb;
          d.collapse_pre_fp32 = s.pre[k & 1]; d.collapse_norm_w_fp16 = norm; d.collapse_out_fp16 = s.out;
          d.collapse_cbuf_fp32 = s.cbuf; d.collapse_inv_rms_fp32 = s.ws; d.next_fn_weight_fp16 = fn;
          d.next_scale_fp32 = scale; d.next_base_fp32 = base; d.out_pre_fp32 = s.pre[1 - (k & 1)];
          d.out_post_fp32 = s.post; d.out_comb_fp32 = s.comb; d.ws_mixes_fp32 = s.ws + kMax * 4;
          d.num_tokens = rows; d.hidden_size = H; d.prev_block_out_fp32 = fp32; d.norm_eps = 1e-6f; d.hc_eps = 1e-6f;
          d.sinkhorn_iters = 20;
          return d;
        };
        const auto da = desc(a), db = desc(b);
        ok(onecat_hc_transition_fp32(&da, stream) == ONECAT_OK, "in one go");
        if (open) ok(onecat_stream_wait_event(stream, mixed) == ONECAT_OK, "join");
        ok(onecat_hc_transition_streams_fp32(&db, stream) == ONECAT_OK, "streams");
        ok(onecat_event_record(ready, stream) == ONECAT_OK && onecat_stream_wait_event(lane, ready) == ONECAT_OK, "fork");
        ok(onecat_hc_transition_mixes_fp32(&db, lane) == ONECAT_OK, "mixes");
        ok(onecat_event_record(mixed, lane) == ONECAT_OK, "mixed");
        open = true;
      }
      ok(onecat_stream_sync(stream) == ONECAT_OK && onecat_stream_sync(lane) == ONECAT_OK, "sync");
      const auto same = [&](const void* x, const void* y, size_t bytes, const char* what) {
        std::vector<unsigned char> u(bytes), v(bytes);
        cudaMemcpy(u.data(), x, bytes, cudaMemcpyDeviceToHost); cudaMemcpy(v.data(), y, bytes, cudaMemcpyDeviceToHost);
        size_t other = 0, set = 0;
        for (size_t i = 0; i < bytes; ++i) { other += u[i] != v[i]; set += u[i] != 0; }
        ++checked; if (other || !set) { ++wrong; std::printf("rows %d fp32 %d %s: %zu of %zu bytes differ, %zu not 0\n", rows, fp32, what, other, bytes, set); }
      };
      same(a.hidden, b.hidden, size_t(kMax) * 4 * H * 4, "hidden"); same(a.out, b.out, size_t(rows) * H * 2, "next input");
      same(a.pre[0], b.pre[0], rows * 16, "pre 0"); same(a.pre[1], b.pre[1], rows * 16, "pre 1");
      same(a.post, b.post, rows * 16, "post"); same(a.comb, b.comb, rows * 64, "comb");
    }
  }
  std::printf("mHC beside: %d comparisons, %d wrong\n", checked, wrong);
  return wrong != 0;
}
