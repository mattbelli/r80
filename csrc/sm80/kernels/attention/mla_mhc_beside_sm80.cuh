// SPDX-License-Identifier: Apache-2.0
// r80 — The mHC transition of a small step in two launches (see onecat/ops_mhc_beside.h).
// Part of mla_mhc_split80.cu, whose kernels it launches.
#pragma once

#include "onecat/ops_mhc_beside.h"

namespace {

// The same step for up to T rows of 8, with all loads of a block at once and the sums over the lanes side
// by side: a block waits for the memory once instead of five times. Same numbers, bit for bit.
template <int T>
__global__ __launch_bounds__(256, 4) void v41_mhc_expand_collapse_proj_few_h5120_kernel(
    const __half* __restrict__ prev_block_out, float4* __restrict__ hidden_inout,
    const float* __restrict__ post_fp32, const float* __restrict__ comb_fp32,
    const float* __restrict__ collapse_pre_fp32, float4* __restrict__ collapse_cbuf,
    const __half* __restrict__ next_fn_fp16, float* __restrict__ partials_fp32,
    int32_t num_tokens) {
  static_assert(T >= 1 && T <= 8);
  constexpr int kQuads = 5120 / 4, kSplits = 160, kValues = 26;
  __shared__ float4 s_x[T][4][8];
  const int split = static_cast<int>(blockIdx.x);
  const int first = static_cast<int>(blockIdx.y) * T;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int s = lane >> 3, col = lane & 7, at = split * 8 + col;
  const int tok = first + warp;
  const auto quad = [](uint2 u) {
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  };
  uint2 wu[3];
#pragma unroll
  for (int r = 0; r < 3; ++r)
    wu[r] = reinterpret_cast<const uint2*>(next_fn_fp16)[(warp * 3 + r) * (4 * kQuads) +
                                                         s * kQuads + at];
  if (warp < T && tok < num_tokens) {
    float4* const own = hidden_inout + static_cast<size_t>(tok) * 4 * kQuads + s * kQuads + at;
    const float4 before = *own;
    const float4 x = quad(reinterpret_cast<const uint2*>(
        prev_block_out)[static_cast<size_t>(tok) * kQuads + at]);
    const float ps = post_fp32[tok * 4 + s], cps = collapse_pre_fp32[tok * 4 + s];
    const float* const c = comb_fp32 + tok * 16 + s;
    const float c0 = c[0], c1 = c[4], c2 = c[8], c3 = c[12];
    s_x[warp][s][col] = before;
    __syncwarp();
    const float4 a0 = s_x[warp][0][col], a1 = s_x[warp][1][col];
    const float4 a2 = s_x[warp][2][col], a3 = s_x[warp][3][col];
    const auto mixed = [&](float v, float q0, float q1, float q2, float q3) {
      return fmaf(ps, v, fmaf(c3, q3, fmaf(c2, q2, fmaf(c1, q1, c0 * q0))));
    };
    const float4 now = make_float4(
        mixed(x.x, a0.x, a1.x, a2.x, a3.x), mixed(x.y, a0.y, a1.y, a2.y, a3.y),
        mixed(x.z, a0.z, a1.z, a2.z, a3.z), mixed(x.w, a0.w, a1.w, a2.w, a3.w));
    __syncwarp();
    s_x[warp][s][col] = now;
    *own = now;
    float xsq = fmaf(now.x, now.x, fmaf(now.y, now.y, fmaf(now.z, now.z, now.w * now.w)));
    float v[4] = {cps * now.x, cps * now.y, cps * now.z, cps * now.w};
#pragma unroll
    for (int mask = 8; mask <= 16; mask <<= 1)
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] += __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
    float csq = 0.0f;
    if (s == 0) {
      collapse_cbuf[static_cast<size_t>(tok) * kQuads + at] = make_float4(v[0], v[1], v[2], v[3]);
      csq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      xsq += __shfl_xor_sync(0xFFFFFFFFu, xsq, mask);
      if (mask <= 4) csq += __shfl_xor_sync(0xFFFFFFFFu, csq, mask);
    }
    if (lane == 0) {
      partials_fp32[(tok * kValues + 24) * kSplits + split] = xsq;
      partials_fp32[(tok * kValues + 25) * kSplits + split] = csq;
    }
  }
  __syncthreads();
  float d[3][T];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const float4 w = quad(wu[r]);
#pragma unroll
    for (int m = 0; m < T; ++m) {
      const float4 x = s_x[m][s][col];
      d[r][m] = fmaf(x.x, w.x, fmaf(x.y, w.y, fmaf(x.z, w.z, x.w * w.w)));
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
#pragma unroll
    for (int i = 0; i < 3 * T; ++i)
      d[i / T][i % T] += __shfl_xor_sync(0xFFFFFFFFu, d[i / T][i % T], mask);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < 3 * T; ++i)
      if (first + i % T < num_tokens)
        partials_fp32[((first + i % T) * kValues + warp * 3 + i / T) * kSplits + split] =
            d[i / T][i % T];
  }
}

OnecatStatus check_beside(const OnecatHcTransitionDesc* desc, const char* what) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("%s: null desc", what);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->num_tokens < 0 || desc->num_tokens > ONECAT_HC_BESIDE_MAX_TOKENS ||
      desc->hidden_size != 5120 || desc->sinkhorn_iters <= 0 || !desc->prev_block_out ||
      !desc->hidden_inout_fp32 || !desc->prev_post_fp32 || !desc->prev_comb_fp32 ||
      !desc->collapse_pre_fp32 || !desc->collapse_norm_w_fp16 || !desc->collapse_out_fp16 ||
      !desc->collapse_cbuf_fp32 || !desc->next_fn_weight_fp16 || !desc->next_scale_fp32 ||
      !desc->next_base_fp32 || !desc->out_pre_fp32 || !desc->out_post_fp32 ||
      !desc->out_comb_fp32 || !desc->ws_mixes_fp32 ||
      desc->ws_mixes_fp32 == desc->collapse_cbuf_fp32) {
    onecat::detail::set_last_error("%s: invalid args", what);
    return ONECAT_ERR_INVALID_ARG;
  }
  return ONECAT_OK;
}

// The norm of the next input (blocks 1..5 of each row) or the mixes (block 0) from the partial sums.
OnecatStatus launch_reduce(const OnecatHcTransitionDesc* d, bool mixes, const char* what,
                                  cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(d->num_tokens), mixes ? 1u : 5u);
  const auto kernel = d->num_tokens <= 32 ? v41_mhc_sinkhorn_reduce_scale_fast_kernel<160>
                                          : v41_mhc_sinkhorn_reduce_scale_fast_kernel<80>;
  kernel<<<grid, 256, 0, stream>>>(
      d->ws_mixes_fp32, d->collapse_cbuf_fp32,
      static_cast<const __half*>(d->collapse_norm_w_fp16),
      static_cast<__half*>(d->collapse_out_fp16), d->next_scale_fp32, d->next_base_fp32,
      d->out_pre_fp32, d->out_post_fp32, d->out_comb_fp32, d->num_tokens, d->norm_eps, d->hc_eps,
      d->sinkhorn_iters, mixes ? 0 : 1);
  return onecat::detail::check_cuda(cudaGetLastError(), what);
}

}  // namespace

extern "C" {

OnecatStatus onecat_hc_transition_streams_fp32(const OnecatHcTransitionDesc* desc,
                                               OnecatStream stream) {
  constexpr const char* kWhat = "onecat_hc_transition_streams_fp32";
  const OnecatStatus ok = check_beside(desc, kWhat);
  if (ok != ONECAT_OK || desc->num_tokens == 0) return ok;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, kWhat);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t rows = desc->num_tokens;
  const auto* const fn = static_cast<const __half*>(desc->next_fn_weight_fp16);
  if (rows <= 8 && !desc->prev_block_out_fp32) {
    const auto kernel = rows == 1   ? v41_mhc_expand_collapse_proj_few_h5120_kernel<1>
                        : rows <= 4 ? v41_mhc_expand_collapse_proj_few_h5120_kernel<4>
                        : rows <= 6 ? v41_mhc_expand_collapse_proj_few_h5120_kernel<6>
                                    : v41_mhc_expand_collapse_proj_few_h5120_kernel<8>;
    kernel<<<160, 256, 0, cu_stream>>>(
        static_cast<const __half*>(desc->prev_block_out),
        reinterpret_cast<float4*>(desc->hidden_inout_fp32), desc->prev_post_fp32,
        desc->prev_comb_fp32, desc->collapse_pre_fp32,
        reinterpret_cast<float4*>(desc->collapse_cbuf_fp32), fn, desc->ws_mixes_fp32, rows);
  } else {
    const dim3 grid(rows <= 32 ? 160u : 80u, static_cast<unsigned>((rows + 7) / 8));
    const auto kernel =
        rows <= 32 ? (desc->prev_block_out_fp32 ? v41_mhc_expand_collapse_proj160_h5120_kernel<true>
                                                : v41_mhc_expand_collapse_proj160_h5120_kernel<false>)
                   : (desc->prev_block_out_fp32 ? v41_mhc_expand_collapse_proj80_h5120_kernel<true>
                                                : v41_mhc_expand_collapse_proj80_h5120_kernel<false>);
    kernel<<<grid, 256, 0, cu_stream>>>(
        desc->prev_block_out, desc->hidden_inout_fp32, desc->prev_post_fp32, desc->prev_comb_fp32,
        desc->collapse_pre_fp32, desc->collapse_cbuf_fp32, fn, desc->ws_mixes_fp32, rows);
  }
  const OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(), kWhat);
  return st == ONECAT_OK ? launch_reduce(desc, false, kWhat, cu_stream) : st;
}

OnecatStatus onecat_hc_transition_mixes_fp32(const OnecatHcTransitionDesc* desc,
                                             OnecatStream stream) {
  constexpr const char* kWhat = "onecat_hc_transition_mixes_fp32";
  const OnecatStatus ok = check_beside(desc, kWhat);
  if (ok != ONECAT_OK || desc->num_tokens == 0) return ok;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, kWhat);
  return launch_reduce(desc, true, kWhat, onecat::detail::unwrap_stream(stream));
}

}  // extern "C"
