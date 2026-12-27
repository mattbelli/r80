// SPDX-License-Identifier: Apache-2.0
// Bit-exact determinism + FP32-reference parity test for SM80 MXFP4 QPN MoE decode
// (`onecat_moe_mxfp4_qpn_forward_fp32`), covering all `moe_qpn_w2_route_zb_kernel`
// instantiations (M in {1, 6, 16, 32, 64}, including S=384 dynamic SMEM > 48 KB).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"

namespace {

constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float e8m0_to_float(uint8_t s) {
  if (s == 0u || s == 255u) return 0.0f;
  uint32_t bits = static_cast<uint32_t>(s) << 23;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint32_t xorshift32(uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

inline void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA FAIL %s: %s\n", msg, cudaGetErrorString(err));
    std::exit(1);
  }
}

inline void check_ok(OnecatStatus st, const char* msg) {
  if (st != ONECAT_OK) {
    std::fprintf(stderr, "ONECAT FAIL %s: st=%d (%s)\n", msg,
                 static_cast<int>(st), onecat_last_error());
    std::exit(1);
  }
}

void cpu_ref_mxfp4_moe(
    const std::vector<half>& hidden, const std::vector<uint8_t>& w13_codes,
    const std::vector<uint8_t>& w13_scales,
    const std::vector<uint8_t>& w2_codes, const std::vector<uint8_t>& w2_scales,
    const std::vector<int32_t>& expert_ids,
    const std::vector<float>& expert_weights,
    const std::vector<half>& shared_fp16, int M, int top_k, int H, int I,
    std::vector<float>& out) {
  out.assign(static_cast<size_t>(M) * H, 0.0f);
  const size_t w13_c_stride = static_cast<size_t>(2 * I) * (H / 2);
  const size_t w13_s_stride = static_cast<size_t>(2 * I) * (H / 32);
  const size_t w2_c_stride = static_cast<size_t>(H) * (I / 2);
  const size_t w2_s_stride = static_cast<size_t>(H) * (I / 32);

  std::vector<float> act(I, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int r = 0; r < top_k; ++r) {
      const int e = expert_ids[m * top_k + r];
      const float prob = expert_weights[m * top_k + r];
      const uint8_t* c13 = w13_codes.data() + e * w13_c_stride;
      const uint8_t* s13 = w13_scales.data() + e * w13_s_stride;
      for (int i = 0; i < I; ++i) {
        double gsum = 0.0;
        double usum = 0.0;
        const uint8_t* cg = c13 + static_cast<size_t>(i) * (H / 2);
        const uint8_t* sg = s13 + static_cast<size_t>(i) * (H / 32);
        const uint8_t* cu = c13 + static_cast<size_t>(I + i) * (H / 2);
        const uint8_t* su = s13 + static_cast<size_t>(I + i) * (H / 32);
        for (int k = 0; k < H; k += 32) {
          const float fg = e8m0_to_float(sg[k >> 5]);
          const float fu = e8m0_to_float(su[k >> 5]);
          for (int j = 0; j < 32; j += 2) {
            const float x0 = __half2float(hidden[static_cast<size_t>(m) * H + k + j]);
            const float x1 = __half2float(hidden[static_cast<size_t>(m) * H + k + j + 1]);
            const uint8_t bg = cg[(k + j) >> 1];
            const uint8_t bu = cu[(k + j) >> 1];
            gsum += x0 * kE2M1Lut[bg & 0xF] * fg + x1 * kE2M1Lut[bg >> 4] * fg;
            usum += x0 * kE2M1Lut[bu & 0xF] * fu + x1 * kE2M1Lut[bu >> 4] * fu;
          }
        }
        const float gate = static_cast<float>(gsum);
        const float up = static_cast<float>(usum);
        act[i] = (gate / (1.0f + std::exp(-gate))) * up * prob;
      }
      const uint8_t* c2 = w2_codes.data() + e * w2_c_stride;
      const uint8_t* s2 = w2_scales.data() + e * w2_s_stride;
      for (int n = 0; n < H; ++n) {
        double acc = 0.0;
        const uint8_t* cn = c2 + static_cast<size_t>(n) * (I / 2);
        const uint8_t* sn = s2 + static_cast<size_t>(n) * (I / 32);
        for (int k = 0; k < I; k += 32) {
          const float f2 = e8m0_to_float(sn[k >> 5]);
          for (int j = 0; j < 32; j += 2) {
            const uint8_t b2 = cn[(k + j) >> 1];
            acc += act[k + j] * kE2M1Lut[b2 & 0xF] * f2 +
                   act[k + j + 1] * kE2M1Lut[b2 >> 4] * f2;
          }
        }
        out[static_cast<size_t>(m) * H + n] += static_cast<float>(acc);
      }
    }
    for (int n = 0; n < H; ++n) {
      out[static_cast<size_t>(m) * H + n] +=
          __half2float(shared_fp16[static_cast<size_t>(m) * H + n]);
    }
  }
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  check_ok(onecat_session_create(0, &sess), "session_create");
  check_ok(onecat_stream_create(sess, 0, &stream), "stream_create");

  constexpr int E = 16;
  constexpr int H = 5120;
  constexpr int I = 576;
  constexpr int TOP_K = 6;
  constexpr int MAX_M = 64;
  constexpr int REPEATS = 16;

  uint32_t rng = 0x1CA75EEDu;
  const size_t w13_code_bytes = static_cast<size_t>(E) * (2 * I) * (H / 2);
  const size_t w13_scale_bytes = static_cast<size_t>(E) * (2 * I) * (H / 32);
  const size_t w2_code_bytes = static_cast<size_t>(E) * H * (I / 2);
  const size_t w2_scale_bytes = static_cast<size_t>(E) * H * (I / 32);

  std::vector<uint8_t> h_w13_c(w13_code_bytes), h_w13_s(w13_scale_bytes);
  std::vector<uint8_t> h_w2_c(w2_code_bytes), h_w2_s(w2_scale_bytes);
  for (auto& b : h_w13_c) b = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
  for (auto& b : h_w2_c) b = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
  for (auto& b : h_w13_s) b = static_cast<uint8_t>(118u + (xorshift32(rng) & 7u));
  for (auto& b : h_w2_s) b = static_cast<uint8_t>(118u + (xorshift32(rng) & 7u));

  std::vector<half> h_hidden(static_cast<size_t>(MAX_M) * H);
  std::vector<half> h_shared(static_cast<size_t>(MAX_M) * H);
  for (auto& v : h_hidden) {
    float f = (static_cast<float>(xorshift32(rng) & 1023u) / 512.0f - 1.0f) * 0.25f;
    v = __float2half_rn(f);
  }
  for (auto& v : h_shared) {
    float f = (static_cast<float>(xorshift32(rng) & 1023u) / 512.0f - 1.0f) * 0.1f;
    v = __float2half_rn(f);
  }

  std::vector<int32_t> h_eids(static_cast<size_t>(MAX_M) * TOP_K);
  std::vector<float> h_ewts(static_cast<size_t>(MAX_M) * TOP_K);
  for (int m = 0; m < MAX_M; ++m) {
    int base = static_cast<int>(xorshift32(rng) % E);
    float sum = 0.0f;
    for (int r = 0; r < TOP_K; ++r) {
      h_eids[m * TOP_K + r] = (base + r * 3) % E;
      float w = 0.1f + static_cast<float>(xorshift32(rng) & 255u) / 255.0f;
      h_ewts[m * TOP_K + r] = w;
      sum += w;
    }
    for (int r = 0; r < TOP_K; ++r) h_ewts[m * TOP_K + r] /= sum;
  }

  void *d_w13_c = nullptr, *d_w13_s = nullptr, *d_w2_c = nullptr, *d_w2_s = nullptr;
  float *d_w13_g = nullptr, *d_w2_g = nullptr, *d_out = nullptr, *d_ewts = nullptr;
  half *d_hidden = nullptr, *d_shared = nullptr;
  int32_t* d_eids = nullptr;
  void* d_ws = nullptr;
  const size_t ws_bytes = 128ull * 1024ull * 1024ull;

  check_cuda(cudaMalloc(&d_w13_c, w13_code_bytes), "malloc w13_c");
  check_cuda(cudaMalloc(&d_w13_s, w13_scale_bytes), "malloc w13_s");
  check_cuda(cudaMalloc(&d_w2_c, w2_code_bytes), "malloc w2_c");
  check_cuda(cudaMalloc(&d_w2_s, w2_scale_bytes), "malloc w2_s");
  check_cuda(cudaMalloc(&d_w13_g, E * sizeof(float)), "malloc w13_g");
  check_cuda(cudaMalloc(&d_w2_g, E * sizeof(float)), "malloc w2_g");
  check_cuda(cudaMalloc(&d_hidden, h_hidden.size() * sizeof(half)), "malloc hidden");
  check_cuda(cudaMalloc(&d_shared, h_shared.size() * sizeof(half)), "malloc shared");
  check_cuda(cudaMalloc(&d_eids, h_eids.size() * sizeof(int32_t)), "malloc eids");
  check_cuda(cudaMalloc(&d_ewts, h_ewts.size() * sizeof(float)), "malloc ewts");
  check_cuda(cudaMalloc(&d_out, static_cast<size_t>(MAX_M) * H * sizeof(float)), "malloc out");
  check_cuda(cudaMalloc(&d_ws, ws_bytes), "malloc ws");

  check_cuda(cudaMemcpy(d_w13_c, h_w13_c.data(), w13_code_bytes, cudaMemcpyHostToDevice), "h2d w13_c");
  check_cuda(cudaMemcpy(d_w13_s, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice), "h2d w13_s");
  check_cuda(cudaMemcpy(d_w2_c, h_w2_c.data(), w2_code_bytes, cudaMemcpyHostToDevice), "h2d w2_c");
  check_cuda(cudaMemcpy(d_w2_s, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice), "h2d w2_s");
  check_cuda(cudaMemcpy(d_hidden, h_hidden.data(), h_hidden.size() * sizeof(half), cudaMemcpyHostToDevice), "h2d hidden");
  check_cuda(cudaMemcpy(d_shared, h_shared.data(), h_shared.size() * sizeof(half), cudaMemcpyHostToDevice), "h2d shared");
  check_cuda(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d eids");
  check_cuda(cudaMemcpy(d_ewts, h_ewts.data(), h_ewts.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d ewts");

  OnecatMoeMxfp4PrepackDesc pp13{d_w13_c, d_w13_s, d_w13_g, d_ws, ws_bytes, E, 2 * I, H};
  OnecatMoeMxfp4PrepackDesc pp2{d_w2_c, d_w2_s, d_w2_g, d_ws, ws_bytes, E, H, I};
  check_ok(onecat_moe_mxfp4_qpn_prepack(sess, &pp13, stream), "prepack w13");
  check_ok(onecat_moe_mxfp4_qpn_prepack(sess, &pp2, stream), "prepack w2");
  check_ok(onecat_stream_sync(stream), "sync prepack");

  const int test_ms[] = {1, 6, 16, 32, 64};
  for (int M : test_ms) {
    OnecatMoeMxfp4ForwardDesc desc{};
    desc.hidden_states = d_hidden;
    desc.w13_qcodes = d_w13_c;
    desc.w13_qscales = d_w13_s;
    desc.w13_gscales = d_w13_g;
    desc.w2_qcodes = d_w2_c;
    desc.w2_qscales = d_w2_s;
    desc.w2_gscales = d_w2_g;
    desc.expert_ids = d_eids;
    desc.expert_weights = d_ewts;
    desc.shared_out_fp16 = d_shared;
    desc.output_fp32 = d_out;
    desc.workspace = d_ws;
    desc.workspace_bytes = ws_bytes;
    desc.num_tokens = M;
    desc.num_experts = E;
    desc.top_k = TOP_K;
    desc.hidden_size = H;
    desc.intermediate_size = I;
    desc.swiglu_limit = 0.0f;

    const size_t n_elem = static_cast<size_t>(M) * H;
    std::vector<float> first(n_elem), cur(n_elem);
    for (int r = 0; r < REPEATS; ++r) {
      check_cuda(cudaMemset(d_out, 0x5A, n_elem * sizeof(float)), "poison out");
      check_ok(onecat_moe_mxfp4_qpn_forward_fp32(sess, &desc, stream), "mxfp4 forward");
      check_ok(onecat_stream_sync(stream), "sync forward");
      check_cuda(cudaMemcpy(r == 0 ? first.data() : cur.data(), d_out,
                            n_elem * sizeof(float), cudaMemcpyDeviceToHost),
                 "d2h out");
      if (r > 0 && std::memcmp(first.data(), cur.data(), n_elem * sizeof(float)) != 0) {
        int diffs = 0;
        for (size_t i = 0; i < n_elem; ++i) {
          if (first[i] != cur[i]) ++diffs;
        }
        std::fprintf(stderr,
                     "FAIL non-deterministic output for M=%d on repeat %d (%d diffs)\n",
                     M, r, diffs);
        return 1;
      }
    }
    if (M <= 6) {
      std::vector<float> ref;
      cpu_ref_mxfp4_moe(h_hidden, h_w13_c, h_w13_s, h_w2_c, h_w2_s, h_eids,
                        h_ewts, h_shared, M, TOP_K, H, I, ref);
      double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
      for (size_t i = 0; i < n_elem; ++i) {
        max_abs = std::max(max_abs, std::abs(static_cast<double>(first[i]) - ref[i]));
        dot += static_cast<double>(first[i]) * ref[i];
        na += static_cast<double>(first[i]) * first[i];
        nb += static_cast<double>(ref[i]) * ref[i];
      }
      const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
      std::printf("PASS M=%2d: %d/%d bit-exact repeats, max_abs=%.6f cos=%.8f\n",
                  M, REPEATS, REPEATS, max_abs, cos);
      if (cos < 0.9999 || max_abs > 0.05) {
        std::fprintf(stderr, "FAIL parity M=%d: max_abs=%.6f cos=%.8f\n",
                     M, max_abs, cos);
        return 1;
      }
    } else {
      std::printf("PASS M=%2d: %d/%d bit-exact repeats\n", M, REPEATS, REPEATS);
    }
  }

  cudaFree(d_ws);
  cudaFree(d_out);
  cudaFree(d_ewts);
  cudaFree(d_eids);
  cudaFree(d_shared);
  cudaFree(d_hidden);
  cudaFree(d_w2_g);
  cudaFree(d_w13_g);
  cudaFree(d_w2_s);
  cudaFree(d_w2_c);
  cudaFree(d_w13_s);
  cudaFree(d_w13_c);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("=== ALL SM80 MXFP4 DECODE DETERMINISM TESTS PASSED ===\n");
  return 0;
}
