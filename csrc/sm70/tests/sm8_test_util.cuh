// SPDX-License-Identifier: Apache-2.0
// Shared helpers of the SM8 tests: a host-side packer written from the layout
// comment in sm8_common.cuh, small device buffers and error checks.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "onecat/runtime.h"

namespace sm8_test {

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

inline uint32_t next(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

inline float gauss(uint32_t& s) {
  float t = 0.0f;
  for (int i = 0; i < 6; ++i) t += static_cast<float>(next(s)) / 4294967296.0f;
  return (t - 3.0f) * 1.4142f;
}

// One SM8 plane: the values the kernel must reproduce, plus the packed bytes.
struct Plane {
  std::vector<float> value;  // [n_pad, k]
  std::vector<uint8_t> q;
  std::vector<half> s;
};

// Pack-file layout from sm8_common.cuh, written from its header comment.
inline Plane make_plane(int n, int k, float amp, uint32_t seed) {
  const int np = (n + 63) / 64 * 64;
  Plane p;
  p.value.assign(size_t(np) * k, 0.0f);
  p.q.assign(size_t(np) * k, 0);
  p.s.assign(size_t(np) * (k / 128), __float2half(0.0f));
  const int workers = 16;
  std::vector<std::thread> pool;
  for (int w = 0; w < workers; ++w)
    pool.emplace_back([&, w] {
      for (int r = w; r < n; r += workers) {
        uint32_t rng = seed * 2654435761u + r * 40503u + 1u;
        const int t = r / 64, g = r % 8, half_i = (r / 8) % 2, jj = (r % 64) / 16;
        for (int kg = 0; kg < k / 128; ++kg) {
          const half sc = __float2half(amp * (0.5f + (next(rng) & 255) / 256.0f) / 127.0f);
          const float sf = __half2float(sc);
          p.s[(size_t(kg) * (np / 8) + t * 8 + g) * 8 + 2 * jj + half_i] = sc;
          for (int c = 0; c < 128; ++c) {
            const int mag = std::min(127, int(std::fabs(gauss(rng)) * 42.0f));
            const bool neg = (next(rng) & 1) && mag > 0;
            const int col = kg * 128 + c, k16 = col / 16, kk = col % 16;
            const int L = g * 4 + (kk % 8) / 2;
            const size_t vec = size_t(k16) * np + t * 64 + 2 * L + (jj >> 1);
            const int word = 2 * (jj & 1) + half_i;
            const int byte = (kk >> 3) + 2 * (kk & 1);
            const size_t at = vec * 16 + word * 4;
            p.q[at + byte] |= uint8_t(mag);
            p.q[at + (byte + 1) % 4] |= uint8_t(neg ? 0x80 : 0);
            p.value[size_t(r) * k + col] = (neg ? -mag : mag) * sf;
          }
        }
      }
    });
  for (auto& th : pool) th.join();
  return p;
}

struct DevBuf {
  void* p = nullptr;
  size_t bytes = 0;
  explicit DevBuf(size_t n) : bytes(n) { check_cuda(cudaMalloc(&p, n), "malloc"); }
  DevBuf(const DevBuf&) = delete;
  ~DevBuf() { cudaFree(p); }
  // cudaMemcpy from pageable memory returns before the last bytes arrive, and other
  // streams do not wait for it.
  void put(const void* h) {
    check_cuda(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice), "put");
    check_cuda(cudaDeviceSynchronize(), "put sync");
  }
};

}  // namespace sm8_test
