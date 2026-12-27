// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ decode MoE: route tables built next to the operands (one gate/up operand
// per token) against the separate route launch (one operand per assignment, same signs). Both
// must give the same bits, also with unroutable assignments and more than 8 rows per expert.

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kH = 5120, kI = 768, kTop = 6, kExperts = 12, kMaxRows = 60;

void ok(bool good, const char* what) {
  if (good) return;
  std::fprintf(stderr, "FAIL %s (%s)\n", what, onecat_last_error());
  std::exit(1);
}

template <class T>
T* gpu(size_t n) {
  T* p = nullptr;
  ok(cudaMalloc(&p, n * sizeof(T)) == cudaSuccess, "cudaMalloc");
  return p;
}

// Small uploads may return before they have arrived; the kernels run on another stream.
template <class T>
T* upload(T* dst, const std::vector<T>& src) {
  ok(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaStreamSynchronize(nullptr) == cudaSuccess, "upload");
  return dst;
}

uint64_t state = 88172645463325252ull;
uint64_t rnd() {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state;
}

half* signs(size_t n) {
  std::vector<half> v(n);
  for (auto& x : v) {
    const uint64_t u = rnd();
    x = __float2half(((u & 1) ? 1.0f : -1.0f) * (0.5f + static_cast<float>(u >> 8 & 255) / 256.0f));
  }
  return upload(gpu<half>(n), v);
}

}  // namespace

int main() {
  OnecatSession sess{};
  OnecatStream stream{};
  ok(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  ok(onecat_stream_create(sess, 0, &stream) == ONECAT_OK, "stream");

  const size_t trellis = static_cast<size_t>(kH) * kI * 3 / 8;
  std::vector<uint64_t> bits(trellis * 3 * kExperts / 8);
  for (auto& b : bits) b = rnd();
  const auto w = reinterpret_cast<int64_t>(upload(gpu<uint64_t>(bits.size()), bits));
  const half *in = signs(kH), *down_in = signs(kExperts * kI), *mid = signs(kExperts * kI * 2);
  const half* down_out = signs(static_cast<size_t>(kExperts) * kH);
  std::vector<int64_t> p(kExperts * 9);
  for (int e = 0; e < kExperts; ++e) {
    for (int proj = 0; proj < 3; ++proj) {
      int64_t* const at = &p[e * 9 + proj * 3];
      at[0] = w + static_cast<int64_t>((e * 3 + proj) * trellis);
      at[1] = reinterpret_cast<int64_t>(proj < 2 ? in : down_in + e * kI);
      at[2] = reinterpret_cast<int64_t>(proj < 2 ? mid + (e * 2 + proj) * kI
                                                 : down_out + static_cast<int64_t>(e) * kH);
    }
  }
  const int64_t* const ptrs = upload(gpu<int64_t>(p.size()), p);
  const half* const x = signs(static_cast<size_t>(kMaxRows) * kH);
  int32_t* const ids = gpu<int32_t>(kMaxRows * kTop);
  float* const weights = gpu<float>(kMaxRows * kTop);
  float* const out = gpu<float>(static_cast<size_t>(kMaxRows) * kH);
  size_t ws_bytes = 0;
  ok(onecat_moe_fitq_workspace_bytes(kMaxRows, kH, kI, kTop, kExperts, 0, false, &ws_bytes) == ONECAT_OK,
     "workspace");
  uint8_t* const ws = gpu<uint8_t>(ws_bytes);

  for (const int rot : {128, 256, 512, 1024}) {
    for (const int rows : {1, 2, 5, 6, 8, 9, 24, 53, 54, 60}) {
      std::vector<int32_t> id(rows * kTop);
      std::vector<float> wt(rows * kTop);
      for (int i = 0; i < rows * kTop; ++i) {
        // One expert is in every row, and some assignments lead nowhere.
        id[i] = i % kTop == 0 ? 3 : static_cast<int32_t>(rnd() % (kExperts + 2)) - 1;
        wt[i] = static_cast<float>(rnd() % 1000) / 3000.0f;
      }
      upload(ids, id);
      upload(weights, wt);
      std::vector<float> got[2];
      for (int shared = 0; shared < 2; ++shared) {
        ok(cudaMemset(ws, 0xAB, ws_bytes) == cudaSuccess &&
               cudaStreamSynchronize(nullptr) == cudaSuccess, "clear");
        OnecatMoeFitqDesc d{};
        d.hidden_states = x;
        d.topk_ids = ids;
        d.topk_weights = weights;
        d.packed_ptrs = ptrs;
        d.output = out;
        d.workspace = ws;
        d.workspace_bytes = ws_bytes;
        d.num_tokens = rows;
        d.num_global_experts = d.num_local_experts = kExperts;
        d.top_k = kTop;
        d.hidden_size = kH;
        d.intermediate_size = kI;
        d.gate_code = d.up_code = d.down_code = 2;  // t3
        d.gate_unit = d.up_unit = d.down_unit = 0.004f;
        d.swiglu_limit = 10.0f;
        d.rot_in_gu = rot;
        d.input_dtype = ONECAT_DTYPE_FP16;
        d.output_dtype = ONECAT_DTYPE_FP32;
        d.is_decode = true;
        d.shared_gu_suh = shared == 1;
        ok(onecat_moe_fitq_forward(sess, &d, stream) == ONECAT_OK, "forward");
        ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
        got[shared].resize(static_cast<size_t>(rows) * kH);
        ok(cudaMemcpy(got[shared].data(), out, got[shared].size() * 4,
                      cudaMemcpyDeviceToHost) == cudaSuccess, "download");
      }
      size_t differ = 0, zero = 0;
      for (size_t i = 0; i < got[0].size(); ++i) {
        differ += std::memcmp(&got[0][i], &got[1][i], 4) != 0;
        zero += got[0][i] == 0.0f;
      }
      std::printf("rotation %4d, %2d rows: %zu of %zu values differ\n", rot, rows, differ,
                  got[0].size());
      ok(differ == 0, "values differ");
      ok(zero < got[0].size() / 2, "output is empty");
    }
  }
  std::puts("PASS");
  return 0;
}
