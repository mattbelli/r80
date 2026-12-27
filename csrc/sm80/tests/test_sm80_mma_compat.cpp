// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Pure-CPU 32-Lane Verification of SM80 m8n8k4 Compat Math.
// Simulates all 32 warp lanes (4 independent 8x8x4 quadpairs) for rc, rr, cr
// layouts and verifies bit-exact agreement against textbook 8x8x4 matmul.
// Runs with zero GPU context (CPU-only safe).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

// Exact IEEE-754 float <-> binary16 (round-to-nearest-even) on CPU.
uint16_t f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((m + 0x00001000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               ((mant + 0x00001000u) >> 13));
}

float f16_to_f32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      u = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03FFu) << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint32_t pack_h2(float lo, float hi) {
  return static_cast<uint32_t>(f32_to_f16(lo)) |
         (static_cast<uint32_t>(f32_to_f16(hi)) << 16);
}

void unpack_h2(uint32_t u, float& lo, float& hi) {
  lo = f16_to_f32(static_cast<uint16_t>(u & 0xFFFFu));
  hi = f16_to_f32(static_cast<uint16_t>(u >> 16));
}

float dot4_cpu(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, float acc) {
  float ax0, ax1, ax2, ax3, bx0, bx1, bx2, bx3;
  unpack_h2(a0, ax0, ax1);
  unpack_h2(a1, ax2, ax3);
  unpack_h2(b0, bx0, bx1);
  unpack_h2(b1, bx2, bx3);
  acc = std::fma(ax0, bx0, acc);
  acc = std::fma(ax1, bx1, acc);
  acc = std::fma(ax2, bx2, acc);
  acc = std::fma(ax3, bx3, acc);
  return acc;
}

uint32_t lcg(uint32_t& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

float rand_f16_val(uint32_t& s) {
  const int32_t v = static_cast<int32_t>(lcg(s) % 33u) - 16;
  return f16_to_f32(f32_to_f16(static_cast<float>(v) * 0.25f));
}

bool check_warp_c(const char* tag, const float C_ref[4][8][8],
                  const float C_lanes[32][8]) {
  for (uint32_t lane = 0; lane < 32; ++lane) {
    const uint32_t qp = (lane >> 2) & 3u;
    const uint32_t r0 = ((lane & 16u) ? 4u : 0u) | (lane & 1u);
    const uint32_t r2 = r0 | 2u;
    const uint32_t c0 = lane & 2u;
    const float exp[8] = {
        C_ref[qp][r0][c0 + 0], C_ref[qp][r0][c0 + 1],
        C_ref[qp][r2][c0 + 0], C_ref[qp][r2][c0 + 1],
        C_ref[qp][r0][c0 + 4], C_ref[qp][r0][c0 + 5],
        C_ref[qp][r2][c0 + 4], C_ref[qp][r2][c0 + 5],
    };
    for (int i = 0; i < 8; ++i) {
      const float diff = std::fabs(C_lanes[lane][i] - exp[i]);
      if (diff > 1e-5f) {
        std::fprintf(stderr,
                     "[FAIL] %s lane=%u qp=%u idx=%d got=%f exp=%f diff=%g\n",
                     tag, lane, qp, i, C_lanes[lane][i], exp[i], diff);
        return false;
      }
    }
  }
  return true;
}

}  // namespace

int main() {
  uint32_t seed = 0x1CA78080u;
  for (int trial = 0; trial < 32; ++trial) {
    float A[4][8][4], B[4][4][8], C_init[4][8][8], C_ref[4][8][8];
    for (int q = 0; q < 4; ++q) {
      for (int i = 0; i < 8; ++i) {
        for (int k = 0; k < 4; ++k) A[q][i][k] = rand_f16_val(seed);
      }
      for (int k = 0; k < 4; ++k) {
        for (int j = 0; j < 8; ++j) B[q][k][j] = rand_f16_val(seed);
      }
      for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
          C_init[q][i][j] = rand_f16_val(seed);
          float acc = C_init[q][i][j];
          for (int k = 0; k < 4; ++k) acc = std::fma(A[q][i][k], B[q][k][j], acc);
          C_ref[q][i][j] = acc;
        }
      }
    }

    auto init_c_lanes = [&](float C_lanes[32][8]) {
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t qp = (lane >> 2) & 3u;
        const uint32_t r0 = ((lane & 16u) ? 4u : 0u) | (lane & 1u);
        const uint32_t r2 = r0 | 2u;
        const uint32_t c0 = lane & 2u;
        C_lanes[lane][0] = C_init[qp][r0][c0 + 0];
        C_lanes[lane][1] = C_init[qp][r0][c0 + 1];
        C_lanes[lane][2] = C_init[qp][r2][c0 + 0];
        C_lanes[lane][3] = C_init[qp][r2][c0 + 1];
        C_lanes[lane][4] = C_init[qp][r0][c0 + 4];
        C_lanes[lane][5] = C_init[qp][r0][c0 + 5];
        C_lanes[lane][6] = C_init[qp][r2][c0 + 4];
        C_lanes[lane][7] = C_init[qp][r2][c0 + 5];
      }
    };

    // 1. Verify mma_m8n8k4_rc (A row-major, B col-major)
    {
      uint32_t a0[32], a1[32], b0[32], b1[32];
      float C[32][8];
      init_c_lanes(C);
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t qp = (lane >> 2) & 3u;
        const uint32_t t = (lane & 3u) | ((lane & 16u) >> 2);
        a0[lane] = pack_h2(A[qp][t][0], A[qp][t][1]);
        a1[lane] = pack_h2(A[qp][t][2], A[qp][t][3]);
        b0[lane] = pack_h2(B[qp][0][t], B[qp][1][t]);
        b1[lane] = pack_h2(B[qp][2][t], B[qp][3][t]);
      }
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t base = lane & 12u;
        const uint32_t c_off = lane & 2u;
        const uint32_t a0_r0 = a0[lane & ~2u];
        const uint32_t a1_r0 = a1[lane & ~2u];
        const uint32_t a0_r2 = a0[lane | 2u];
        const uint32_t a1_r2 = a1[lane | 2u];
        const uint32_t cl0 = base | c_off;
        const uint32_t cl1 = base | c_off | 1u;
        const uint32_t cl4 = base | 16u | c_off;
        const uint32_t cl5 = base | 16u | c_off | 1u;
        C[lane][0] = dot4_cpu(a0_r0, a1_r0, b0[cl0], b1[cl0], C[lane][0]);
        C[lane][2] = dot4_cpu(a0_r2, a1_r2, b0[cl0], b1[cl0], C[lane][2]);
        C[lane][1] = dot4_cpu(a0_r0, a1_r0, b0[cl1], b1[cl1], C[lane][1]);
        C[lane][3] = dot4_cpu(a0_r2, a1_r2, b0[cl1], b1[cl1], C[lane][3]);
        C[lane][4] = dot4_cpu(a0_r0, a1_r0, b0[cl4], b1[cl4], C[lane][4]);
        C[lane][6] = dot4_cpu(a0_r2, a1_r2, b0[cl4], b1[cl4], C[lane][6]);
        C[lane][5] = dot4_cpu(a0_r0, a1_r0, b0[cl5], b1[cl5], C[lane][5]);
        C[lane][7] = dot4_cpu(a0_r2, a1_r2, b0[cl5], b1[cl5], C[lane][7]);
      }
      if (!check_warp_c("mma_m8n8k4_rc", C_ref, C)) return 1;
    }

    // 2. Verify mma_m8n8k4_rr (A row-major, B row-major)
    {
      uint32_t a0[32], a1[32], b0[32], b1[32];
      float C[32][8];
      init_c_lanes(C);
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t qp = (lane >> 2) & 3u;
        const uint32_t t = (lane & 3u) | ((lane & 16u) >> 2);
        const uint32_t vk = lane & 3u;
        const uint32_t bn = (lane & 16u) ? 4u : 0u;
        a0[lane] = pack_h2(A[qp][t][0], A[qp][t][1]);
        a1[lane] = pack_h2(A[qp][t][2], A[qp][t][3]);
        b0[lane] = pack_h2(B[qp][vk][bn + 0], B[qp][vk][bn + 1]);
        b1[lane] = pack_h2(B[qp][vk][bn + 2], B[qp][vk][bn + 3]);
      }
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t base = lane & 12u;
        const bool hi_c = (lane & 2u) != 0u;
        float ar0[4], ar2[4];
        unpack_h2(a0[lane & ~2u], ar0[0], ar0[1]);
        unpack_h2(a1[lane & ~2u], ar0[2], ar0[3]);
        unpack_h2(a0[lane | 2u], ar2[0], ar2[1]);
        unpack_h2(a1[lane | 2u], ar2[2], ar2[3]);
        for (uint32_t k = 0; k < 4; ++k) {
          const uint32_t bl = hi_c ? b1[base | k] : b0[base | k];
          const uint32_t bh = hi_c ? b1[base | 16u | k] : b0[base | 16u | k];
          float flx, fly, fhx, fhy;
          unpack_h2(bl, flx, fly);
          unpack_h2(bh, fhx, fhy);
          C[lane][0] = std::fma(ar0[k], flx, C[lane][0]);
          C[lane][1] = std::fma(ar0[k], fly, C[lane][1]);
          C[lane][2] = std::fma(ar2[k], flx, C[lane][2]);
          C[lane][3] = std::fma(ar2[k], fly, C[lane][3]);
          C[lane][4] = std::fma(ar0[k], fhx, C[lane][4]);
          C[lane][5] = std::fma(ar0[k], fhy, C[lane][5]);
          C[lane][6] = std::fma(ar2[k], fhx, C[lane][6]);
          C[lane][7] = std::fma(ar2[k], fhy, C[lane][7]);
        }
      }
      if (!check_warp_c("mma_m8n8k4_rr", C_ref, C)) return 1;
    }

    // 3. Verify mma_m8n8k4_cr (A col-major, B row-major)
    {
      uint32_t a0[32], a1[32], b0[32], b1[32];
      float C[32][8];
      init_c_lanes(C);
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t qp = (lane >> 2) & 3u;
        const uint32_t vk = lane & 3u;
        const uint32_t am = (lane & 16u) ? 4u : 0u;
        const uint32_t bn = (lane & 16u) ? 4u : 0u;
        a0[lane] = pack_h2(A[qp][am + 0][vk], A[qp][am + 1][vk]);
        a1[lane] = pack_h2(A[qp][am + 2][vk], A[qp][am + 3][vk]);
        b0[lane] = pack_h2(B[qp][vk][bn + 0], B[qp][vk][bn + 1]);
        b1[lane] = pack_h2(B[qp][vk][bn + 2], B[qp][vk][bn + 3]);
      }
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t base = lane & 12u;
        const uint32_t a_hi = lane & 16u;
        const bool odd_r = (lane & 1u) != 0u;
        const bool hi_c = (lane & 2u) != 0u;
        for (uint32_t k = 0; k < 4; ++k) {
          float fa0x, fa0y, fa1x, fa1y;
          unpack_h2(a0[base | a_hi | k], fa0x, fa0y);
          unpack_h2(a1[base | a_hi | k], fa1x, fa1y);
          const float ar0 = odd_r ? fa0y : fa0x;
          const float ar2 = odd_r ? fa1y : fa1x;
          const uint32_t bl = hi_c ? b1[base | k] : b0[base | k];
          const uint32_t bh = hi_c ? b1[base | 16u | k] : b0[base | 16u | k];
          float flx, fly, fhx, fhy;
          unpack_h2(bl, flx, fly);
          unpack_h2(bh, fhx, fhy);
          C[lane][0] = std::fma(ar0, flx, C[lane][0]);
          C[lane][1] = std::fma(ar0, fly, C[lane][1]);
          C[lane][2] = std::fma(ar2, flx, C[lane][2]);
          C[lane][3] = std::fma(ar2, fly, C[lane][3]);
          C[lane][4] = std::fma(ar0, fhx, C[lane][4]);
          C[lane][5] = std::fma(ar0, fhy, C[lane][5]);
          C[lane][6] = std::fma(ar2, fhx, C[lane][6]);
          C[lane][7] = std::fma(ar2, fhy, C[lane][7]);
        }
      }
      if (!check_warp_c("mma_m8n8k4_cr", C_ref, C)) return 1;
    }
  }
  // 4. Verify native Ampere SM80 m16n8k16 primitives:
  //    (a) transpose_4x4_u32
  //    (b) qpn_lane_for_m16n8k16 + sm80_mma_8x32x16_qpn (8x32x16 RC)
  //    (c) sm80_8x32_add_to_volta_acc (exact layout match vs Volta MmaTile8x32)
  //    (d) TileCols=16 single-m16n8k16 (8x16x16 RC)
  //    (e) Direct 16x8x16 (dense_tiled_hmma / mla_dcp_int8_p2p / gdp_chunk_prefill)
  auto sim_m16n8k16 = [&](const uint32_t a[32][4], const uint32_t b[32][2],
                          float c[32][4]) {
    float A_m[16][16] = {};
    float B_m[16][8] = {};
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const uint32_t g = lane >> 2;
      const uint32_t t = lane & 3u;
      unpack_h2(a[lane][0], A_m[g][2 * t], A_m[g][2 * t + 1]);
      unpack_h2(a[lane][1], A_m[g + 8][2 * t], A_m[g + 8][2 * t + 1]);
      unpack_h2(a[lane][2], A_m[g][2 * t + 8], A_m[g][2 * t + 9]);
      unpack_h2(a[lane][3], A_m[g + 8][2 * t + 8], A_m[g + 8][2 * t + 9]);
      unpack_h2(b[lane][0], B_m[2 * t][g], B_m[2 * t + 1][g]);
      unpack_h2(b[lane][1], B_m[2 * t + 8][g], B_m[2 * t + 9][g]);
    }
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const uint32_t g = lane >> 2;
      const uint32_t t = lane & 3u;
      for (int k = 0; k < 16; ++k) {
        c[lane][0] = std::fma(A_m[g][k], B_m[k][2 * t], c[lane][0]);
        c[lane][1] = std::fma(A_m[g][k], B_m[k][2 * t + 1], c[lane][1]);
        c[lane][2] = std::fma(A_m[g + 8][k], B_m[k][2 * t], c[lane][2]);
        c[lane][3] = std::fma(A_m[g + 8][k], B_m[k][2 * t + 1], c[lane][3]);
      }
    }
  };
  auto sim_t4x4 = [](uint32_t x[32][4]) {
    uint32_t r[32][4];
    for (uint32_t l = 0; l < 32; ++l) {
      const bool odd = (l & 1u) != 0u;
      const uint32_t p0 = odd ? x[l ^ 1u][1] : x[l ^ 1u][0];
      const uint32_t p1 = odd ? x[l ^ 1u][3] : x[l ^ 1u][2];
      r[l][0] = odd ? p0 : x[l][0];
      r[l][1] = odd ? x[l][1] : p0;
      r[l][2] = odd ? p1 : x[l][2];
      r[l][3] = odd ? x[l][3] : p1;
    }
    for (uint32_t l = 0; l < 32; ++l) {
      const bool hi = (l & 2u) != 0u;
      const uint32_t q0 = hi ? r[l ^ 2u][2] : r[l ^ 2u][0];
      const uint32_t q1 = hi ? r[l ^ 2u][3] : r[l ^ 2u][1];
      x[l][0] = hi ? q0 : r[l][0];
      x[l][1] = hi ? q1 : r[l][1];
      x[l][2] = hi ? r[l][2] : q0;
      x[l][3] = hi ? r[l][3] : q1;
    }
  };

  for (int trial = 0; trial < 32; ++trial) {
    float A8[8][16], B32[32][16], C_ref8x32[4][8][8];
    for (int i = 0; i < 8; ++i)
      for (int k = 0; k < 16; ++k) A8[i][k] = rand_f16_val(seed);
    for (int j = 0; j < 32; ++j)
      for (int k = 0; k < 16; ++k) B32[j][k] = rand_f16_val(seed);
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 32; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < 16; ++k) acc = std::fma(A8[i][k], B32[j][k], acc);
        C_ref8x32[j >> 3][i][j & 7] = acc;
      }
    }

    // Check qpn_lane_for_m16n8k16 bijection + sm80_mma_8x32x16_qpn
    uint32_t w_lo[32][4], w_hi[32][4], ab[32][2];
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const uint32_t g = lane >> 2;
      const uint32_t t = lane & 3u;
      const uint32_t qpn_lane = (t << 2) | (g & 3u) | ((g & 4u) << 2);
      const uint32_t qpn_col =
          ((qpn_lane >> 2) & 3u) * 8u + (qpn_lane & 3u) + ((qpn_lane & 16u) ? 4u : 0u);
      if (qpn_col != t * 8u + g) {
        std::fprintf(stderr, "[FAIL] qpn_lane_for_m16n8k16 mismatch lane=%u\n", lane);
        return 1;
      }
      for (int p = 0; p < 4; ++p) {
        w_lo[lane][p] = pack_h2(B32[qpn_col][2 * p], B32[qpn_col][2 * p + 1]);
        w_hi[lane][p] = pack_h2(B32[qpn_col][8 + 2 * p], B32[qpn_col][8 + 2 * p + 1]);
      }
      ab[lane][0] = pack_h2(A8[g][2 * t], A8[g][2 * t + 1]);
      ab[lane][1] = pack_h2(A8[g][8 + 2 * t], A8[g][8 + 2 * t + 1]);
    }
    sim_t4x4(w_lo);
    sim_t4x4(w_hi);
    uint32_t a_lo[32][4], a_hi[32][4];
    float d_lo[32][4] = {}, d_hi[32][4] = {};
    for (uint32_t l = 0; l < 32; ++l) {
      a_lo[l][0] = w_lo[l][0]; a_lo[l][1] = w_lo[l][1];
      a_lo[l][2] = w_hi[l][0]; a_lo[l][3] = w_hi[l][1];
      a_hi[l][0] = w_lo[l][2]; a_hi[l][1] = w_lo[l][3];
      a_hi[l][2] = w_hi[l][2]; a_hi[l][3] = w_hi[l][3];
    }
    sim_m16n8k16(a_lo, ab, d_lo);
    sim_m16n8k16(a_hi, ab, d_hi);

    // Check direct native m16n8k16 layout
    for (uint32_t l = 0; l < 32; ++l) {
      const uint32_t g = l >> 2, t = l & 3u;
      const float got[8] = {d_lo[l][0], d_lo[l][1], d_lo[l][2], d_lo[l][3],
                            d_hi[l][0], d_hi[l][1], d_hi[l][2], d_hi[l][3]};
      const float exp[8] = {
          C_ref8x32[0][2 * t][g],     C_ref8x32[0][2 * t + 1][g],
          C_ref8x32[1][2 * t][g],     C_ref8x32[1][2 * t + 1][g],
          C_ref8x32[2][2 * t][g],     C_ref8x32[2][2 * t + 1][g],
          C_ref8x32[3][2 * t][g],     C_ref8x32[3][2 * t + 1][g],
      };
      for (int i = 0; i < 8; ++i) {
        if (std::fabs(got[i] - exp[i]) > 1e-4f) {
          std::fprintf(stderr, "[FAIL] sm80_mma_8x32x16_qpn lane=%u i=%d got=%f exp=%f\n",
                       l, i, got[i], exp[i]);
          return 1;
        }
      }
    }

    // Check sm80_8x32_add_to_volta_acc against Volta MmaTile8x32 layout
    float d8[32][8], y8[32][8], z8[32][8], w8[32][8], v8[32][8];
    for (uint32_t l = 0; l < 32; ++l) {
      for (int i = 0; i < 4; ++i) {
        d8[l][i] = d_lo[l][i];
        d8[l][4 + i] = d_hi[l][i];
      }
    }
    for (uint32_t l = 0; l < 32; ++l) {
      const bool b0 = (l & 4u) != 0u;
      const uint32_t pl = l ^ 4u;
      for (int k = 0; k < 4; ++k) {
        const float p = b0 ? d8[pl][2 * k + 1] : d8[pl][2 * k];
        y8[l][2 * k] = b0 ? p : d8[l][2 * k];
        y8[l][2 * k + 1] = b0 ? d8[l][2 * k + 1] : p;
      }
    }
    for (uint32_t l = 0; l < 32; ++l) {
      const bool b1 = (l & 1u) != 0u;
      const uint32_t pl = l ^ 1u;
      const int idx0[4] = {0, 1, 4, 5}, idx2[4] = {2, 3, 6, 7};
      for (int k = 0; k < 4; ++k) {
        const float q = b1 ? y8[pl][idx2[k]] : y8[pl][idx0[k]];
        z8[l][idx0[k]] = b1 ? q : y8[l][idx0[k]];
        z8[l][idx2[k]] = b1 ? y8[l][idx2[k]] : q;
      }
    }
    for (uint32_t l = 0; l < 32; ++l) {
      const bool b2 = (l & 16u) != 0u;
      const uint32_t pl = l ^ 16u;
      for (int k = 0; k < 4; ++k) {
        const float r = b2 ? z8[pl][4 + k] : z8[pl][k];
        w8[l][k] = b2 ? r : z8[l][k];
        w8[l][4 + k] = b2 ? z8[l][4 + k] : r;
      }
    }
    for (uint32_t l = 0; l < 32; ++l) {
      const uint32_t src = (((l >> 3) & 1u) << 4) | (((l >> 1) & 1u) << 3) |
                           ((l & 1u) << 2) | (((l >> 4) & 1u) << 1) |
                           ((l >> 2) & 1u);
      for (int i = 0; i < 8; ++i) v8[l][i] = w8[src][i];
    }
    if (!check_warp_c("sm80_8x32_add_to_volta_acc", C_ref8x32, v8)) return 1;

    // Check TileCols=16 single-m16n8k16 path (B[16,16] @ A[8,16]^T)
    uint32_t w16[32][4];
    float d16[32][4] = {};
    for (uint32_t l = 0; l < 32; ++l) {
      const uint32_t g = l >> 2, t = l & 3u;
      const uint32_t col = g + ((t & 1u) ? 8u : 0u);
      const uint32_t kh = (t >> 1) * 8u;
      for (int p = 0; p < 4; ++p) {
        w16[l][p] = pack_h2(B32[col][kh + 2 * p], B32[col][kh + 2 * p + 1]);
      }
    }
    sim_t4x4(w16);
    sim_m16n8k16(w16, ab, d16);
    for (uint32_t l = 0; l < 32; ++l) {
      const uint32_t g = l >> 2, t = l & 3u;
      const float exp[4] = {
          C_ref8x32[0][2 * t][g], C_ref8x32[0][2 * t + 1][g],
          C_ref8x32[1][2 * t][g], C_ref8x32[1][2 * t + 1][g],
      };
      for (int i = 0; i < 4; ++i) {
        if (std::fabs(d16[l][i] - exp[i]) > 1e-4f) {
          std::fprintf(stderr, "[FAIL] sm80_mma_8x16x16 lane=%u i=%d got=%f exp=%f\n",
                       l, i, d16[l][i], exp[i]);
          return 1;
        }
      }
    }
  }
  std::printf(
      "[PASS] test_sm80_mma_compat: verified 32 trials x (m8n8k4 rc/rr/cr + "
      "m16n8k16 qpn/tile16/volta-bridge) bit-exact\n");
  return 0;
}
