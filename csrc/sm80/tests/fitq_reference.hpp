// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ MoE written out in plain host code, for kernel tests:
//   W = diag(svh) H (unit (Q - centre)) H diag(suh), Q from the shift-register trellis of a code.
// With `i8` the gate/up and down inputs are rounded to one int8 scale per row, as in the kernels.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace fitq_reference {

// A tile is a ring of 64 steps with `bits` new bits of the register (`state_bits` long) each,
// then `fine_bits` more bits for every weight, each step's in one byte per weight.
struct Code {
  int id;  // of the kernels
  int bits, state_bits, fine_bits, delta;
  bool syav, third_nibble;
  double centre;
  int words() const { return 2 * bits + 8 * fine_bits; }
};

inline constexpr Code kCodes[] = {
    {1, 10, 32, 0, 0, true, false, 32347.0 / 256.0},  // t2p5
    {2, 12, 32, 0, 0, true, false, 32347.0 / 256.0},  // t3
    {3, 6, 24, 2, 4, false, false, 21.0},             // t3p5 = fq3p5
    {4, 8, 32, 2, 4, false, true, 28.5},              // t4 = fq4
    {7, 8, 32, 0, 0, false, true, 22.5},              // fq2
    {8, 10, 32, 0, 0, false, true, 22.5},             // fq2p5
    {9, 8, 32, 1, 8, false, false, 19.0},             // fq3
};

inline const Code& code(int id) {
  for (const Code& c : kCodes) {
    if (c.id == id) return c;
  }
  return kCodes[0];
}

inline uint32_t nibble_sums(uint32_t v) { return (v & 0x0F0F0F0Fu) + (v >> 4 & 0x0F0F0F0Fu); }

// Q as [n][k] from input-major tiles [k/16][n/16].
inline std::vector<uint8_t> decode(const uint32_t* words, int n, int k, const Code& c) {
  constexpr uint32_t kMul[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
  constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  constexpr uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  const int ring = 64 * c.bits;
  std::vector<uint8_t> q(static_cast<size_t>(n) * k);
  for (int tk = 0; tk < k / 16; ++tk) {
    for (int tn = 0; tn < n / 16; ++tn) {
      const uint32_t* const w = words + (static_cast<size_t>(tk) * (n / 16) + tn) * c.words();
      for (int step = 0; step < 64; ++step) {
        uint32_t state = 0;
        for (int b = 0; b < c.state_bits; ++b) {
          const int at = ((step + 1) * c.bits - c.state_bits + b + ring) % ring;
          state = state << 1 | (w[at >> 5] >> (31 - (at & 31)) & 1u);
        }
        const int phase = step & 3;
        uint32_t v;
        if (c.syav) {
          const uint32_t r = state * kMul[phase];
          v = (r & 0x87878787u) * 0x11u + r;
        } else {
          v = nibble_sums(state * kK0[phase]);
          if (c.third_nibble) v += state * kK1[phase] & 0x0F0F0F0Fu;
        }
        uint8_t* const row = &q[(static_cast<size_t>(tn) * 16 + (step >> 2)) * k];
        for (int i = 0; i < 4; ++i) {
          uint32_t fine = 0;
          if (c.fine_bits > 0) {
            const int per_word = 8 / c.fine_bits;
            const uint32_t lane = w[2 * c.bits + step / per_word] >> (8 * i) & 255u;
            fine = lane >> (c.fine_bits * (step % per_word)) & ((1u << c.fine_bits) - 1u);
          }
          row[tk * 16 + 4 * phase + i] = uint8_t((v >> (8 * i) & 255u) + c.delta * fine);
        }
      }
    }
  }
  return q;
}

inline void hadamard(std::vector<double>& v, int block) {
  for (size_t at = 0; at < v.size(); at += block) {
    for (int d = 1; d < block; d <<= 1) {
      for (int i = 0; i < block; ++i) {
        if (i & d) continue;
        const double a = v[at + i], b = v[at + i + d];
        v[at + i] = a + b;
        v[at + i + d] = a - b;
      }
    }
  }
  for (double& x : v) x /= std::sqrt(static_cast<double>(block));
}

inline void round_i8(std::vector<double>& v) {
  double peak = 1e-8;
  for (const double x : v) peak = std::max(peak, std::fabs(x));
  for (double& x : v) x = std::nearbyint(x * 127.0 / peak) * peak / 127.0;
}

struct Matrix {
  std::vector<uint8_t> q;  // [n][k]
  std::vector<float> suh, svh;
  double unit = 0, centre = 0;
  int rot_in = 128;

  std::vector<double> times(std::vector<double> x, bool i8) const {
    for (size_t i = 0; i < x.size(); ++i) x[i] *= suh[i];
    hadamard(x, rot_in);
    if (i8) round_i8(x);
    std::vector<double> y(svh.size());
    for (size_t n = 0; n < y.size(); ++n) {
      const uint8_t* const row = &q[n * x.size()];
      double sum = 0;
      for (size_t i = 0; i < x.size(); ++i) sum += (row[i] - centre) * x[i];
      y[n] = sum * unit * std::fabs(svh[n]);
    }
    hadamard(y, 128);
    for (size_t n = 0; n < y.size(); ++n) y[n] = std::copysign(1.0, svh[n]) * y[n];
    return y;
  }
};

struct Expert {
  Matrix gate, up, down;

  std::vector<double> forward(const std::vector<double>& x, double limit, bool i8) const {
    std::vector<double> g = gate.times(x, i8);
    const std::vector<double> u = up.times(x, i8);
    for (size_t i = 0; i < g.size(); ++i) {
      const double a = limit > 0 ? std::min(g[i], limit) : g[i];
      const double b = limit > 0 ? std::clamp(u[i], -limit, limit) : u[i];
      g[i] = a / (1.0 + std::exp(-a)) * b;
    }
    return down.times(g, i8);
  }
};

}  // namespace fitq_reference
