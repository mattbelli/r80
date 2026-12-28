// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ MoE kernels against the same sums in plain host code, for every served
// width, with and without the SwiGLU clamp, in small (decode) and large (prefill) steps. The host
// code itself is checked against values of the official independent FITQ 2.0 reader.

#include "fitq_reference.hpp"

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kExperts = 9;
constexpr int kMixed = 10;  // every matrix has a code of its own, named in its trellis pointer
constexpr int kNewCodes[] = {7, 8, 9, 3, 4};  // fq2, fq2p5, fq3, fq3p5, fq4

constexpr double unit(int code) { return code == kMixed ? 0.03125 : 0.002; }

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
    ok(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) ==
               cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess, "upload");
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

std::vector<float> scales(size_t n) {
  std::vector<float> v(n);
  for (float& x : v) {
    const uint64_t u = rnd();
    x = ((u & 1) ? 1.0f : -1.0f) * (0.5f + static_cast<float>(u >> 8 & 255) / 256.0f);
  }
  return v;
}

// `n`: with zeros behind the values, if there are fewer.
int64_t upload_half(Pool& pool, const std::vector<float>& v, size_t n = 0) {
  std::vector<half> h(std::max(v.size(), n), __float2half(0.0f));
  for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
  return reinterpret_cast<int64_t>(pool.upload(h));
}

std::vector<uint32_t> random_words(int n, int k, const fitq_reference::Code& c) {
  std::vector<uint32_t> words(static_cast<size_t>(n) * k / 256 * c.words());
  for (uint32_t& w : words) w = static_cast<uint32_t>(rnd() >> 16);
  return words;
}

// FNV-1a of the values that reader2 of Morrowmake/fitq v2.0.0 finds in the first random words.
void check_reference() {
  constexpr uint64_t kWant[] = {0x467A647316B7CF69ull, 0x873B165723880858ull, 0xE000514C29E1946Full, 0x78FF7D54FFA53EB8ull, 0x5A45194E69EA1309ull};
  for (int i = 0; i < 5; ++i) {
    const fitq_reference::Code& c = fitq_reference::code(kNewCodes[i]);
    const std::vector<uint32_t> words = random_words(32, 64, c);
    uint64_t hash = 0xCBF29CE484222325ull;
    for (const uint8_t q : fitq_reference::decode(words.data(), 32, 64, c)) {
      hash = (hash ^ q) * 0x100000001B3ull;
    }
    ok(hash == kWant[i], "the reference decodes a code wrongly");
  }
}

// `own` is the code of this matrix, `code` the one that the operator is told. An expert may be some
// blocks of 128 narrower than the launch.
fitq_reference::Matrix matrix(Pool& pool, int n, int k, int code, int own, int rot_in,
                              const std::vector<float>& suh, const std::vector<float>& svh,
                              int64_t* ptrs, int missing) {
  const fitq_reference::Code& c = fitq_reference::code(own);
  const std::vector<uint32_t> words = random_words(n, k, c);
  fitq_reference::Matrix m{fitq_reference::decode(words.data(), n, k, c), suh, svh,
                           unit(code), c.centre, rot_in};
  ptrs[0] = reinterpret_cast<int64_t>(pool.upload(words));
  if (code == kMixed) ptrs[0] |= int64_t{own | missing << 4} << 56;
  ptrs[1] = upload_half(pool, m.suh, k + 128 * missing);
  ptrs[2] = upload_half(pool, m.svh, n + 128 * missing);
  return m;
}

}  // namespace

int main() {
  check_reference();
  OnecatSession sess{};
  OnecatStream stream{};
  ok(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  ok(onecat_stream_create(sess, 0, &stream) == ONECAT_OK, "stream");

  struct Case {
    int hidden, top, inter, gu_code, down_code, rot;
    bool shared;
    float limit;
    bool one_turn = false;  // the experts share the signs of down's outputs
    bool two_widths = false;
  };
  for (const Case c : {Case{5120, 6, 768, 2, 2, 1024, true, 10.0f}, Case{6144, 8, 768, 1, 2, 1024, true, 0.0f},
                       Case{5120, 6, 768, kMixed, kMixed, 128, true, 10.0f},
                       Case{5120, 6, 768, kMixed, kMixed, 128, true, 10.0f, true},
                       Case{6144, 8, 640, 2, 2, 1024, true, 0.0f}, Case{6144, 8, 640, 1, 2, 512, false, 0.0f},
                       Case{6144, 8, 512, kMixed, kMixed, 128, true, 0.0f},
                       Case{6144, 8, 640, kMixed, kMixed, 128, true, 0.0f, true},
                       Case{6144, 8, 768, kMixed, kMixed, 128, true, 10.0f, true},
                       Case{6144, 8, 768, kMixed, kMixed, 128, true, 0.0f, true, true},
                       Case{6144, 8, 640, kMixed, kMixed, 128, true, 0.0f, false, true}}) {
    Pool pool;
    std::vector<fitq_reference::Expert> experts;
    std::vector<int64_t> ptrs(kExperts * 9);
    const std::vector<float> one_suh = scales(c.hidden), one_svh = scales(c.hidden);
    for (int e = 0; e < kExperts; ++e) {
      int64_t* const p = &ptrs[e * 9];
      std::vector<float> down_svh = scales(c.hidden);
      for (int i = 0; c.one_turn && i < c.hidden; ++i) down_svh[i] = std::copysign(down_svh[i], one_svh[i]);
      const auto own = [](int code) { return code == kMixed ? kNewCodes[rnd() % 5] : code; };
      const int gate_up = own(c.gu_code), down = own(c.down_code);
      const int missing = c.two_widths && e % 3 != 0 ? 1 : 0, inter = c.inter - 128 * missing;
      experts.push_back(
          {matrix(pool, inter, c.hidden, c.gu_code, gate_up, c.rot, c.shared ? one_suh : scales(c.hidden),
                  scales(inter), p, missing),
           matrix(pool, inter, c.hidden, c.gu_code, gate_up, c.rot, c.shared ? one_suh : scales(c.hidden),
                  scales(inter), p + 3, missing),
           matrix(pool, c.hidden, inter, c.down_code, down, 128, scales(inter), down_svh, p + 6, missing)});
    }
    const int64_t* const d_ptrs = pool.upload(ptrs);
    for (const int rows : {1, 7, 60, 200}) {
      std::vector<double> errors;
      for (int run = 0; run < (rows == 1 ? 5 : 1); ++run) {
        const std::vector<float> x = scales(static_cast<size_t>(rows) * c.hidden);
        std::vector<int32_t> ids(rows * c.top);
        std::vector<float> weights(rows * c.top);
        for (int r = 0; r < rows; ++r) {
          const int skip = static_cast<int>(rnd() % kExperts);
          for (int t = 0; t < c.top; ++t) {
            ids[r * c.top + t] = (skip + 1 + t) % kExperts;
            weights[r * c.top + t] = static_cast<float>(1 + rnd() % 1000) / 3000.0f;
          }
        }
        OnecatMoeFitqDesc d{};
        size_t bytes = 0;
        ok(onecat_moe_fitq_workspace_bytes(rows, c.hidden, c.inter, c.top, kExperts, c.down_code, c.shared, &bytes) ==
               ONECAT_OK, "workspace");
        float* const out = pool.gpu<float>(x.size());
        d.hidden_states = reinterpret_cast<const void*>(upload_half(pool, x));
        d.topk_ids = pool.upload(ids);
        d.topk_weights = pool.upload(weights);
        d.packed_ptrs = d_ptrs;
        d.output = out;
        d.workspace = pool.gpu<uint8_t>(bytes);
        d.workspace_bytes = bytes;
        d.num_tokens = rows;
        d.num_global_experts = d.num_local_experts = kExperts;
        d.top_k = c.top;
        d.hidden_size = c.hidden;
        d.intermediate_size = c.inter;
        d.gate_code = d.up_code = c.gu_code;
        d.down_code = c.down_code;
        d.gate_unit = d.up_unit = static_cast<float>(unit(c.gu_code));
        d.down_unit = static_cast<float>(unit(c.down_code));
        d.swiglu_limit = c.limit;
        d.rot_in_gu = c.rot;
        d.input_dtype = ONECAT_DTYPE_FP16;
        d.output_dtype = ONECAT_DTYPE_FP32;
        d.is_decode = rows <= 64;
        d.shared_gu_suh = c.shared;
        d.shared_down_signs = c.one_turn;
        ok(onecat_moe_fitq_forward(sess, &d, stream) == ONECAT_OK, "forward");
        ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
        std::vector<float> got(x.size());
        ok(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess,
           "download");
        // A code next to a rounding tie may land on either side of it, which moves its whole row a
        // little. So the row in the middle has to be exact and the worst one close.
        for (int r = 0; r < rows; r += std::max(1, rows / 7)) {
          const auto* const row = &x[static_cast<size_t>(r) * c.hidden];
          std::vector<double> want(c.hidden, 0.0);
          for (int t = 0; t < c.top; ++t) {
            const auto y = experts[ids[r * c.top + t]].forward({row, row + c.hidden}, c.limit, true);
            for (int i = 0; i < c.hidden; ++i) want[i] += weights[r * c.top + t] * y[i];
          }
          double error = 0, size = 0;
          for (int i = 0; i < c.hidden; ++i) {
            const double diff = got[static_cast<size_t>(r) * c.hidden + i] - want[i];
            error += diff * diff;
            size += want[i] * want[i];
          }
          errors.push_back(std::sqrt(error / size));
        }
      }
      std::sort(errors.begin(), errors.end());
      const double middle = errors[errors.size() / 2], worst = errors.back();
      std::printf("width %d x %d%s, code %d, rotation %4d, %3d rows: relative error %.2e in the middle, "
                  "%.2e at worst\n", c.hidden, c.inter, c.two_widths ? " or less" : "", c.gu_code, c.rot, rows,
                  middle, worst);
      // Large steps with codes per expert keep the results of down in 16 bits.
      const double limit = c.gu_code == kMixed && rows > 64 ? 1e-3 : 1e-5;
      ok(middle < limit && worst < 1e-2, "differs from the reference");
    }
  }
  std::puts("PASS");
  return 0;
}
