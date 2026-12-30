// SPDX-License-Identifier: Apache-2.0
// r80 — Ampere SM80 Single-CTA 24-Head Fused MLA Attention (`dcp_size == 1`).
// Uses native sm_80 `mma.m16n8k16` + `ldmatrix` across 3 x 8 head tiles (zero
// dead head padding, 1x KV load & INT8 dequant per token instead of 2x), with
// fused `attn_sink`, tail-64 inverse RoPE, and `group2_layout` direct emit.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0, <= 128 regs.
#pragma once

#include "mla_dcp_int8_common.cuh"

namespace onecat::mla_detail {

constexpr int kH24DynSmem =
    static_cast<int>(sizeof(half) * (32 * 520) +      // ks[32][520] = 33,280 B
                     sizeof(float) * (8 * 24 * 33) +  // sc8[8][24][33] = 25,344 B
                     sizeof(half) * (24 * 40));       // ps[24][40] = 1,920 B (total 60,544 B)

__device__ __forceinline__ void mla_h24_load_kv_tile(
    int tid, int32_t kb, int32_t count, int32_t local_win_n, int32_t q_start,
    int32_t first_pos, int32_t win_ring_len, const __half* kv_normed_fp16,
    const __half* slot_ring, const int8_t* comp_cache_i8,
    const float* comp_scales_fp32, const int32_t* s_win_pos,
    const int32_t* s_comp_rows, __half* ks) {
  constexpr int D = 512, KLD = D + 8, NT = 256;
  // 4 passes of 2 uint4 each keeps live register count low (<= 112 regs total).
#pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    uint4 v0, v1;
    const int i0 = tid + (pass * 2) * NT;
    const int j0 = i0 >> 6, c0 = (i0 & 63) * 8;
    if (j0 < count) {
      const int32_t ki = kb + j0;
      if (ki < local_win_n) {
        const int32_t wp = s_win_pos[ki];
        const __half* src =
            (kv_normed_fp16 != nullptr && wp >= first_pos)
                ? (kv_normed_fp16 +
                   static_cast<int64_t>(q_start + (wp - first_pos)) * D + c0)
                : (slot_ring + static_cast<int64_t>(wp % win_ring_len) * D + c0);
        v0 = __ldg(reinterpret_cast<const uint4*>(src));
      } else {
        const int32_t row = s_comp_rows[ki - local_win_n];
        const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
            comp_cache_i8 + static_cast<int64_t>(row) * D + c0));
        const float sc = __ldg(comp_scales_fp32 +
                               static_cast<int64_t>(row) * 8 + (c0 >> 6));
        v0 = dequant_i8x8_to_h2x4(raw8, sc);
      }
    } else {
      v0 = make_uint4(0u, 0u, 0u, 0u);
    }

    const int i1 = tid + (pass * 2 + 1) * NT;
    const int j1 = i1 >> 6, c1 = (i1 & 63) * 8;
    if (j1 < count) {
      const int32_t ki = kb + j1;
      if (ki < local_win_n) {
        const int32_t wp = s_win_pos[ki];
        const __half* src =
            (kv_normed_fp16 != nullptr && wp >= first_pos)
                ? (kv_normed_fp16 +
                   static_cast<int64_t>(q_start + (wp - first_pos)) * D + c1)
                : (slot_ring + static_cast<int64_t>(wp % win_ring_len) * D + c1);
        v1 = __ldg(reinterpret_cast<const uint4*>(src));
      } else {
        const int32_t row = s_comp_rows[ki - local_win_n];
        const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
            comp_cache_i8 + static_cast<int64_t>(row) * D + c1));
        const float sc = __ldg(comp_scales_fp32 +
                               static_cast<int64_t>(row) * 8 + (c1 >> 6));
        v1 = dequant_i8x8_to_h2x4(raw8, sc);
      }
    } else {
      v1 = make_uint4(0u, 0u, 0u, 0u);
    }

    *reinterpret_cast<uint4*>(ks + j0 * KLD + c0) = v0;
    *reinterpret_cast<uint4*>(ks + j1 * KLD + c1) = v1;
  }
}

template <bool UseSplitK>
__global__ __launch_bounds__(256, 2) void mla_dcp1_h24_sm80_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ combine_positions,
    __half* __restrict__ out_fp16,
    __half* __restrict__ split_o_fp16,
    float* __restrict__ split_lse_fp32,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t ratio, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, float softmax_scale, int32_t num_splits,
    int32_t max_position, int32_t group2_layout,
    int32_t out_group_stride_tokens, int32_t out_token_offset) {
  constexpr int H = 24;
  constexpr int D = 512;
  constexpr int KLD = D + 8;  // 520
  constexpr int KC = 32;
  constexpr int SLD = 33;     // stride-33 kills bank conflicts
  constexpr int PLD = 40;     // 32 + 8

  extern __shared__ __align__(128) unsigned char dsm[];
  __half* ks = reinterpret_cast<__half*>(dsm);                   // 33,280 B
  float* sc8 = reinterpret_cast<float*>(ks + KC * KLD);          // 25,344 B
  __half* ps = reinterpret_cast<__half*>(sc8 + 8 * H * SLD);     //  1,920 B

  __shared__ int32_t s_win_pos[128];
  __shared__ int32_t s_comp_rows[512];
  __shared__ int32_t s_local_win_n;
  __shared__ int32_t s_local_comp_n;
  __shared__ float run_m[H];
  __shared__ float run_l[H];
  __shared__ float alpha_sh[H];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = UseSplitK ? static_cast<int32_t>(blockIdx.y) : 0;
  if (tok >= num_tokens) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int32_t global_tok = token_offset + tok;
  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + global_tok);
  const int32_t slot = (seq >= 0) ? __ldg(state_slots + seq) : -1;
  const int32_t q_start = (seq >= 0) ? __ldg(query_start_loc + seq) : 0;
  const int32_t first_pos =
      (seq >= 0 && kv_normed_fp16 != nullptr) ? __ldg(positions + q_start)
                                              : INT_MAX;

  // 1. Warp 0 compacts window + compressed top-k keys (dcp_size == 1 -> dcp_mask=0).
  if (warp == 0) {
    mla_dcp_compact_keys(lane, seq, pos, slot, tok, window_size, ratio,
                         block_size, max_blocks_per_seq, topk, 0, 0, 0,
                         virtual_dummy_block, phys_dummy_block, comp_cache_i8,
                         comp_scales_fp32, block_table, topk_indices, s_win_pos,
                         s_comp_rows, s_local_win_n, s_local_comp_n);
  }
  if (tid < H) {
    if constexpr (UseSplitK) {
      run_m[tid] = -1e30f;
      run_l[tid] = 0.0f;
    } else {
      const float sink =
          (attn_sink_fp32 != nullptr) ? __ldg(attn_sink_fp32 + tid) : -1e30f;
      run_m[tid] = sink;
      run_l[tid] = (sink > -1e20f) ? 1.0f : 0.0f;
    }
  }
  __syncthreads();

  const int32_t local_win_n = s_local_win_n;
  const int32_t local_comp_n = s_local_comp_n;
  const int32_t total_keys = local_win_n + local_comp_n;
  const int32_t k_begin =
      UseSplitK ? ((total_keys * split_id) / num_splits) : 0;
  const int32_t k_end =
      UseSplitK ? ((total_keys * (split_id + 1)) / num_splits) : total_keys;

  // Empty range fast exit.
  if (k_begin >= k_end) {
    if constexpr (UseSplitK) {
      const size_t sidx = static_cast<size_t>(tok) * num_splits + split_id;
      if (tid < H) split_lse_fp32[sidx * H + tid] = -1e30f;
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (int idx = tid; idx < H * (D / 8); idx += 256) {
        const int h = idx >> 6;
        const int c = (idx & 63) * 8;
        const size_t out_off =
            (group2_layout != 0)
                ? ((static_cast<size_t>(h >> 3) * out_group_stride_tokens +
                    (out_token_offset + tok)) *
                       8 +
                   (h & 7)) *
                          D +
                      c
                : (static_cast<size_t>(out_token_offset + tok) * H + h) * D + c;
        *reinterpret_cast<uint4*>(out_fp16 + out_off) = z;
      }
    }
    return;
  }

  // 2. Stage Q[24, 512] directly into registers: warp w owns d = w*64..w*64+63
  //    in m16n8k16 B-fragment layout: qb[ks_i (0..3)][hg (0..2)][0..1].
  uint32_t qb[4][3][2];
  const int d_base = warp * 64;
#pragma unroll
  for (int hg = 0; hg < 3; ++hg) {
    const __half* q_row =
        q_fp16 + (static_cast<size_t>(tok) * H + hg * 8 + g) * D + d_base;
#pragma unroll
    for (int ks_i = 0; ks_i < 4; ++ks_i) {
      qb[ks_i][hg][0] =
          __ldg(reinterpret_cast<const uint32_t*>(q_row + ks_i * 16 + t * 2));
      qb[ks_i][hg][1] = __ldg(
          reinterpret_cast<const uint32_t*>(q_row + ks_i * 16 + 8 + t * 2));
    }
  }

  // Output accumulators: oacc[dm (0..3)][hg (0..2)][4] = 48 floats/thread.
  // Represents O^T[dims 0..63][heads 0..23] for this warp's 64-dim slice.
  float oacc[4][3][4];
#pragma unroll
  for (int dm = 0; dm < 4; ++dm)
#pragma unroll
    for (int hg = 0; hg < 3; ++hg)
#pragma unroll
      for (int i = 0; i < 4; ++i) oacc[dm][hg][i] = 0.0f;

  const __half* slot_ring =
      (slot >= 0) ? (win_ring_fp16 +
                     static_cast<int64_t>(slot) * win_ring_len * D)
                  : nullptr;

  // Precompute ldmatrix lane offsets (compile-time invariants).
  const int ldm_a_row = lane & 15;
  const int ldm_a_col = ((lane >> 4) & 1) * 8;
  const int ldm_vt_key = (lane & 7) + ((lane >> 4) & 1) * 8;
  const int ldm_vt_dim = ((lane >> 3) & 1) * 8;
  const int ldm_p_head = lane & 7;
  const int ldm_p_key = ((lane >> 3) & 1) * 8;

  for (int32_t kb = k_begin; kb < k_end; kb += KC) {
    const int32_t count = min(KC, k_end - kb);
    const unsigned lm = (count >= 32) ? 0xFFFFFFFFu : ((1u << count) - 1u);

    // Load 32 keys ONCE for all 24 heads into ks[32][520].
    mla_h24_load_kv_tile(tid, kb, count, local_win_n, q_start, first_pos,
                         win_ring_len, kv_normed_fp16, slot_ring, comp_cache_i8,
                         comp_scales_fp32, s_win_pos, s_comp_rows, ks);
    if (tid == 0) any_rescale = 0u;
    __syncthreads();

    // 3. Q * K^T via native SM80 mma.m16n8k16: A = K[16 x 16], B = Q[8 x 16]^T.
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      float c0_0 = 0.f, c0_1 = 0.f, c0_2 = 0.f, c0_3 = 0.f;
      float c1_0 = 0.f, c1_1 = 0.f, c1_2 = 0.f, c1_3 = 0.f;
      float c2_0 = 0.f, c2_1 = 0.f, c2_2 = 0.f, c2_3 = 0.f;
#pragma unroll
      for (int ks_i = 0; ks_i < 4; ++ks_i) {
        uint32_t a0, a1, a2, a3;
        const uint32_t a_addr = onecat::sm80::smem_u32(
            ks + (kh * 16 + ldm_a_row) * KLD + d_base + ks_i * 16 + ldm_a_col);
        onecat::sm80::ldmatrix_x4(a0, a1, a2, a3, a_addr);
        onecat::sm80::mma_m16n8k16_f16_f32(
            c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3,
            qb[ks_i][0][0], qb[ks_i][0][1], c0_0, c0_1, c0_2, c0_3);
        onecat::sm80::mma_m16n8k16_f16_f32(
            c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3,
            qb[ks_i][1][0], qb[ks_i][1][1], c1_0, c1_1, c1_2, c1_3);
        onecat::sm80::mma_m16n8k16_f16_f32(
            c2_0, c2_1, c2_2, c2_3, a0, a1, a2, a3,
            qb[ks_i][2][0], qb[ks_i][2][1], c2_0, c2_1, c2_2, c2_3);
      }
      const int k0 = kh * 16 + g;
      const int k1 = kh * 16 + g + 8;
      float* w_sc = sc8 + warp * H * SLD;
      w_sc[(0 + t * 2) * SLD + k0] = c0_0;
      w_sc[(0 + t * 2 + 1) * SLD + k0] = c0_1;
      w_sc[(0 + t * 2) * SLD + k1] = c0_2;
      w_sc[(0 + t * 2 + 1) * SLD + k1] = c0_3;

      w_sc[(8 + t * 2) * SLD + k0] = c1_0;
      w_sc[(8 + t * 2 + 1) * SLD + k0] = c1_1;
      w_sc[(8 + t * 2) * SLD + k1] = c1_2;
      w_sc[(8 + t * 2 + 1) * SLD + k1] = c1_3;

      w_sc[(16 + t * 2) * SLD + k0] = c2_0;
      w_sc[(16 + t * 2 + 1) * SLD + k0] = c2_1;
      w_sc[(16 + t * 2) * SLD + k1] = c2_2;
      w_sc[(16 + t * 2 + 1) * SLD + k1] = c2_3;
    }
    __syncthreads();

    // 4. Online softmax: 3 heads/warp x 32 lanes (all 32 keys in 1 warp).
    {
      const bool live = ((lm >> lane) & 1u) != 0u;
#pragma unroll
      for (int pass = 0; pass < 3; ++pass) {
        const int h = warp + pass * 8;
        float raw = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          raw += sc8[(p * H + h) * SLD + lane];
        }
        const float sv = live ? (raw * softmax_scale) : -INFINITY;
        float m = sv;
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) {
          m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, x));
        }
        const float m_old = run_m[h];
        const float l_old = run_l[h];
        const float m_new = (l_old > 0.0f) ? fmaxf(m_old, m) : m;
        const float e = live ? __expf(sv - m_new) : 0.0f;
        float l = e;
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) {
          l += __shfl_xor_sync(0xFFFFFFFFu, l, x);
        }
        ps[h * PLD + lane] = __float2half(e);
        if (lane == 0) {
          const bool changed = (l_old > 0.0f) && (m_new > m_old);
          const float a = changed ? __expf(m_old - m_new) : 1.0f;
          if (changed) any_rescale = 1u;
          alpha_sh[h] = a;
          run_l[h] = l_old * a + l;
          run_m[h] = m_new;
        }
      }
    }
    __syncthreads();

    // 5. Conditional rescale + P * V via mma.m16n8k16:
    //    A = V^T[16 dims x 16 keys] (ldmatrix.x4.trans), B = P[8 heads x 16 keys]^T.
    if (any_rescale) {
#pragma unroll
      for (int hg = 0; hg < 3; ++hg) {
        const float ae = alpha_sh[hg * 8 + t * 2];
        const float ao = alpha_sh[hg * 8 + t * 2 + 1];
#pragma unroll
        for (int dm = 0; dm < 4; ++dm) {
          oacc[dm][hg][0] *= ae;
          oacc[dm][hg][1] *= ao;
          oacc[dm][hg][2] *= ae;
          oacc[dm][hg][3] *= ao;
        }
      }
    }

    // Key half 0 (always live since count >= 1).
    {
      uint32_t pb[3][2];
#pragma unroll
      for (int hg = 0; hg < 3; ++hg) {
        const uint32_t p_addr = onecat::sm80::smem_u32(
            ps + (hg * 8 + ldm_p_head) * PLD + ldm_p_key);
        onecat::sm80::ldmatrix_x2(pb[hg][0], pb[hg][1], p_addr);
      }
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        uint32_t va0, va1, va2, va3;
        const uint32_t v_addr = onecat::sm80::smem_u32(
            ks + ldm_vt_key * KLD + d_base + dm * 16 + ldm_vt_dim);
        onecat::sm80::ldmatrix_x4_trans(va0, va1, va2, va3, v_addr);
#pragma unroll
        for (int hg = 0; hg < 3; ++hg) {
          onecat::sm80::mma_m16n8k16_f16_f32(
              oacc[dm][hg][0], oacc[dm][hg][1], oacc[dm][hg][2], oacc[dm][hg][3],
              va0, va1, va2, va3, pb[hg][0], pb[hg][1],
              oacc[dm][hg][0], oacc[dm][hg][1], oacc[dm][hg][2], oacc[dm][hg][3]);
        }
      }
    }
    if (count > 16) {
      uint32_t pb[3][2];
#pragma unroll
      for (int hg = 0; hg < 3; ++hg) {
        const uint32_t p_addr = onecat::sm80::smem_u32(
            ps + (hg * 8 + ldm_p_head) * PLD + 16 + ldm_p_key);
        onecat::sm80::ldmatrix_x2(pb[hg][0], pb[hg][1], p_addr);
      }
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        uint32_t va0, va1, va2, va3;
        const uint32_t v_addr = onecat::sm80::smem_u32(
            ks + (16 + ldm_vt_key) * KLD + d_base + dm * 16 + ldm_vt_dim);
        onecat::sm80::ldmatrix_x4_trans(va0, va1, va2, va3, v_addr);
#pragma unroll
        for (int hg = 0; hg < 3; ++hg) {
          onecat::sm80::mma_m16n8k16_f16_f32(
              oacc[dm][hg][0], oacc[dm][hg][1], oacc[dm][hg][2], oacc[dm][hg][3],
              va0, va1, va2, va3, pb[hg][0], pb[hg][1],
              oacc[dm][hg][0], oacc[dm][hg][1], oacc[dm][hg][2], oacc[dm][hg][3]);
        }
      }
    }
    __syncthreads();
  }

  // 6. Normalize (+ in-register inverse tail-64 RoPE for !UseSplitK warp 7).
  float inv_e[3], inv_o[3];
#pragma unroll
  for (int hg = 0; hg < 3; ++hg) {
    const float le = run_l[hg * 8 + t * 2];
    const float lo = run_l[hg * 8 + t * 2 + 1];
    inv_e[hg] = (le > 0.0f) ? (1.0f / le) : 0.0f;
    inv_o[hg] = (lo > 0.0f) ? (1.0f / lo) : 0.0f;
  }
#pragma unroll
  for (int dm = 0; dm < 4; ++dm) {
#pragma unroll
    for (int hg = 0; hg < 3; ++hg) {
      oacc[dm][hg][0] *= inv_e[hg];
      oacc[dm][hg][1] *= inv_o[hg];
      oacc[dm][hg][2] *= inv_e[hg];
      oacc[dm][hg][3] *= inv_o[hg];
    }
  }

  if constexpr (!UseSplitK) {
    if (warp == 7 && cos_sin_cache != nullptr) {
      int32_t rp = (combine_positions != nullptr)
                       ? __ldg(combine_positions + tok)
                       : pos;
      if (rp < 0) rp = 0;
      if (rp >= max_position) rp = max_position - 1;
      const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
      const bool is_odd = (g & 1) != 0;
#pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const int pi_lo = (dm * 16 + (g & ~1)) >> 1;
        const int pi_hi = (dm * 16 + 8 + (g & ~1)) >> 1;
        const float c_lo = __ldg(cs + pi_lo), s_lo = -__ldg(cs + 32 + pi_lo);
        const float c_hi = __ldg(cs + pi_hi), s_hi = -__ldg(cs + 32 + pi_hi);
        auto inv_rot = [&](float& v, float cv, float sv) {
          const float vh = __half2float(__float2half_rn(v));
          const float partner = __shfl_xor_sync(0xFFFFFFFFu, vh, 4);
          const float a = is_odd ? partner : vh;
          const float b = is_odd ? vh : partner;
          v = is_odd ? (a * sv + b * cv) : (a * cv - b * sv);
        };
#pragma unroll
        for (int hg = 0; hg < 3; ++hg) {
          inv_rot(oacc[dm][hg][0], c_lo, s_lo);
          inv_rot(oacc[dm][hg][1], c_lo, s_lo);
          inv_rot(oacc[dm][hg][2], c_hi, s_hi);
          inv_rot(oacc[dm][hg][3], c_hi, s_hi);
        }
      }
    }
  }

  // Stage normalized output into SMEM [24, 512] FP16 (24,576 B <= 60,544 B)
  // and emit coalesced 128-bit stores.
  __half* out_sm = reinterpret_cast<__half*>(dsm);
#pragma unroll
  for (int dm = 0; dm < 4; ++dm) {
    const int d0 = d_base + dm * 16 + g;
    const int d1 = d0 + 8;
#pragma unroll
    for (int hg = 0; hg < 3; ++hg) {
      const int he = hg * 8 + t * 2;
      const int ho = he + 1;
      out_sm[he * D + d0] = __float2half_rn(oacc[dm][hg][0]);
      out_sm[ho * D + d0] = __float2half_rn(oacc[dm][hg][1]);
      out_sm[he * D + d1] = __float2half_rn(oacc[dm][hg][2]);
      out_sm[ho * D + d1] = __float2half_rn(oacc[dm][hg][3]);
    }
  }
  __syncthreads();

  if constexpr (UseSplitK) {
    const size_t sidx = static_cast<size_t>(tok) * num_splits + split_id;
    if (tid < H) {
      const float lv = run_l[tid];
      split_lse_fp32[sidx * H + tid] =
          (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
    }
    __half* dst_base = split_o_fp16 + sidx * H * D;
    for (int idx = tid; idx < H * (D / 8); idx += 256) {
      reinterpret_cast<uint4*>(dst_base)[idx] =
          reinterpret_cast<const uint4*>(out_sm)[idx];
    }
  } else {
    for (int idx = tid; idx < H * (D / 8); idx += 256) {
      const int h = idx >> 6;
      const int c = (idx & 63) * 8;
      const size_t out_off =
          (group2_layout != 0)
              ? ((static_cast<size_t>(h >> 3) * out_group_stride_tokens +
                  (out_token_offset + tok)) *
                     8 +
                 (h & 7)) *
                        D +
                    c
              : (static_cast<size_t>(out_token_offset + tok) * H + h) * D + c;
      *reinterpret_cast<uint4*>(out_fp16 + out_off) =
          reinterpret_cast<const uint4*>(out_sm)[idx];
    }
  }
}

__global__ __launch_bounds__(64, 8) void mla_dcp1_h24_splitk_reduce_kernel(
    const __half* __restrict__ split_o_fp16,
    const float* __restrict__ split_lse_fp32,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t num_splits,
    int32_t max_position, int32_t group2_layout,
    int32_t out_group_stride_tokens, int32_t out_token_offset) {
  constexpr int H = 24;
  constexpr int D = 512;
  __shared__ float s_w[16];
  __shared__ float s_inv_z;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tok >= num_tokens || h >= H) return;

  const size_t base_s = static_cast<size_t>(tok) * num_splits;
  if (tid == 0) {
    const float sink =
        (attn_sink_fp32 != nullptr) ? __ldg(attn_sink_fp32 + h) : -1e30f;
    float g_max = sink;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H + h];
      if (lv > -1e20f) g_max = fmaxf(g_max, lv);
    }
    float z = (sink > -1e20f) ? expf(sink - g_max) : 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H + h];
      const float w = (lv > -1e20f) ? expf(lv - g_max) : 0.0f;
      s_w[s] = w;
      z += w;
    }
    s_inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
  }
  __syncthreads();

  const int d = tid * 8;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
  for (int s = 0; s < num_splits; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;
    const uint4 v = *reinterpret_cast<const uint4*>(
        split_o_fp16 + ((base_s + s) * H + h) * D + d);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
    a4 = fmaf(w, f2.x, a4); a5 = fmaf(w, f2.y, a5);
    a6 = fmaf(w, f3.x, a6); a7 = fmaf(w, f3.y, a7);
  }

  const float inv = s_inv_z;
  float v0 = a0 * inv, v1 = a1 * inv, v2 = a2 * inv, v3 = a3 * inv;
  float v4 = a4 * inv, v5 = a5 * inv, v6 = a6 * inv, v7 = a7 * inv;

  if (cos_sin_cache != nullptr && d >= D - 64) {
    int32_t rp = __ldg(positions + tok);
    if (rp < 0) rp = 0;
    if (rp >= max_position) rp = max_position - 1;
    const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const int p0 = (d - (D - 64)) >> 1;
    auto rot_pair = [&](float& x, float& y, int pi) {
      x = __half2float(__float2half_rn(x));
      y = __half2float(__float2half_rn(y));
      const float c = __ldg(cs + pi), s = -__ldg(cs + 32 + pi);
      const float rx = x * c - y * s, ry = x * s + y * c;
      x = rx; y = ry;
    };
    rot_pair(v0, v1, p0 + 0);
    rot_pair(v2, v3, p0 + 1);
    rot_pair(v4, v5, p0 + 2);
    rot_pair(v6, v7, p0 + 3);
  }

  const size_t out_off =
      (group2_layout != 0)
          ? ((static_cast<size_t>(h >> 3) * out_group_stride_tokens +
              (out_token_offset + tok)) *
                 8 +
             (h & 7)) *
                    D +
                d
          : (static_cast<size_t>(out_token_offset + tok) * H + h) * D + d;
  const half2 h0 = __floats2half2_rn(v0, v1);
  const half2 h1 = __floats2half2_rn(v2, v3);
  const half2 h2 = __floats2half2_rn(v4, v5);
  const half2 h3 = __floats2half2_rn(v6, v7);
  *reinterpret_cast<uint4*>(out_fp16 + out_off) = make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2),
      *reinterpret_cast<const uint32_t*>(&h3));
}

// Whether a call fits the 24-head kernels above. `cdesc` says where the combined output goes.
inline bool dcp1_h24_takes(const OnecatMlaDcpInt8AttnDesc* desc,
                           const OnecatMlaDcpCombineDesc* cdesc) {
  return desc->local_q_heads == 24 && desc->head_dim == 512 &&
         cdesc->out_fp16 != nullptr && cdesc->num_shards == 1 &&
         cdesc->num_tokens == desc->num_tokens && cdesc->num_q_heads == 24 &&
         (!cdesc->cos_sin_cache || (cdesc->positions && cdesc->max_position > 0));
}

inline OnecatStatus launch_dcp1_h24(const OnecatMlaDcpInt8AttnDesc* desc,
                                    const OnecatMlaDcpCombineDesc* cdesc, OnecatSession sess,
                                    OnecatStream stream) {
  if (!desc->q_fp16 || !desc->win_ring_fp16 || !desc->token_to_seq ||
      !desc->query_start_loc || !desc->state_slots || !desc->positions ||
      desc->block_size <= 0 || desc->window_size <= 0 ||
      desc->win_ring_len <= 0 ||
      (desc->ratio != 0 && desc->ratio != 1 && desc->ratio != 2) ||
      (desc->ratio > 0 && (!desc->block_table || desc->max_blocks_per_seq <= 0))) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_int8_fused(h24): invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_dcp_int8_fused(h24)");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  const int32_t grp_stride = (cdesc->out_group_stride_tokens > 0)
                                 ? cdesc->out_group_stride_tokens
                                 : cdesc->num_tokens;
  int32_t num_splits = 1;
  if (desc->ratio > 0 && desc->num_tokens < 108 && desc->workspace != nullptr) {
    const int32_t desired =
        (desc->num_tokens <= 16) ? 8 : ((desc->num_tokens <= 48) ? 4 : 2);
    const size_t total_slots =
        static_cast<size_t>(desc->num_tokens) * desired;
    const size_t lse_bytes =
        ((total_slots * 24u * sizeof(float) + 255u) & ~size_t(255u));
    if (lse_bytes + total_slots * 24u * 512u * sizeof(__half) <=
        desc->workspace_bytes) {
      num_splits = desired;
    }
  }
  static std::atomic<uint32_t> g_smem_mask_h24_0{0u};
  static std::atomic<uint32_t> g_smem_mask_h24_1{0u};
  if (num_splits > 1) {
    mla_ensure_max_smem(mla_dcp1_h24_sm80_kernel<true>, g_smem_mask_h24_1,
                        dev_bit, kH24DynSmem);
    const size_t total_slots =
        static_cast<size_t>(desc->num_tokens) * num_splits;
    const size_t lse_bytes =
        ((total_slots * 24u * sizeof(float) + 255u) & ~size_t(255u));
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    auto* split_lse = reinterpret_cast<float*>(ws);
    auto* split_o = reinterpret_cast<__half*>(ws + lse_bytes);
    const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                    static_cast<unsigned int>(num_splits));
    mla_dcp1_h24_sm80_kernel<true><<<grid, 256, kH24DynSmem, cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16),
        static_cast<const __half*>(desc->win_ring_fp16),
        static_cast<const __half*>(desc->kv_normed_fp16),
        static_cast<const int8_t*>(desc->comp_cache_i8),
        desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
        desc->query_start_loc, desc->state_slots, desc->positions,
        desc->topk_indices, nullptr, nullptr, nullptr, nullptr, split_o,
        split_lse, desc->num_tokens, desc->token_offset,
        desc->max_blocks_per_seq, desc->block_size, desc->ratio,
        desc->window_size, desc->win_ring_len, desc->topk,
        desc->virtual_dummy_block, desc->phys_dummy_block,
        desc->softmax_scale, num_splits, cdesc->max_position,
        cdesc->group2_layout, grp_stride, cdesc->out_token_offset);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_dcp_int8_fused(h24_splitk)");
    if (st != ONECAT_OK) return st;
    mla_dcp1_h24_splitk_reduce_kernel<<<
        dim3(static_cast<unsigned int>(desc->num_tokens), 24u), 64, 0,
        cu_stream>>>(
        split_o, split_lse, cdesc->attn_sink_fp32, cdesc->cos_sin_cache,
        cdesc->positions, static_cast<__half*>(cdesc->out_fp16),
        desc->num_tokens, num_splits, cdesc->max_position,
        cdesc->group2_layout, grp_stride, cdesc->out_token_offset);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_dcp_int8_fused(h24_reduce)");
  }
  mla_ensure_max_smem(mla_dcp1_h24_sm80_kernel<false>, g_smem_mask_h24_0,
                      dev_bit, kH24DynSmem);
  mla_dcp1_h24_sm80_kernel<false>
      <<<static_cast<unsigned int>(desc->num_tokens), 256, kH24DynSmem,
         cu_stream>>>(
          static_cast<const __half*>(desc->q_fp16),
          static_cast<const __half*>(desc->win_ring_fp16),
          static_cast<const __half*>(desc->kv_normed_fp16),
          static_cast<const int8_t*>(desc->comp_cache_i8),
          desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
          desc->query_start_loc, desc->state_slots, desc->positions,
          desc->topk_indices, cdesc->attn_sink_fp32, cdesc->cos_sin_cache,
          cdesc->positions, static_cast<__half*>(cdesc->out_fp16), nullptr,
          nullptr, desc->num_tokens, desc->token_offset,
          desc->max_blocks_per_seq, desc->block_size, desc->ratio,
          desc->window_size, desc->win_ring_len, desc->topk,
          desc->virtual_dummy_block, desc->phys_dummy_block,
          desc->softmax_scale, 1, cdesc->max_position, cdesc->group2_layout,
          grp_stride, cdesc->out_token_offset);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_int8_fused(h24)");
}

}  // namespace onecat::mla_detail
