// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Attention: DeepSeek-V4.1 Engram gate over cards that each hold a slice of
// the [4 keys | value] columns. A key only enters its gate through sums, so the cards exchange
// four sums per key and one value per token, a fifth of the columns. Zero getenv, lmem == 0.

#include "mla_common.cuh"

namespace {

// The exchange buffer: per token and key (dot, hidden^2, key^2, 0) as FP32, then per token the
// value as FP16. A card writes zeros for columns it does not hold. Summing the buffer over the
// cards as FP32 completes the sums and leaves the bits of the value pairs as they are: x + 0.
__device__ __forceinline__ uint2* exchanged_value(uint4* exchange, int num_tokens, int tok,
                                                  int h4) {
  return reinterpret_cast<uint2*>(exchange + static_cast<int64_t>(num_tokens) * 4) +
         static_cast<int64_t>(tok) * h4;
}

// All column counts below are in groups of four.
__global__ __launch_bounds__(256, 4) void v41_engram_gate_sums_kernel(
    const float4* __restrict__ hidden, const uint2* __restrict__ local_kv,
    const float4* __restrict__ q_weight, const float4* __restrict__ k_weight,
    uint4* __restrict__ exchange, int num_tokens, int h4, int first, int local) {
  __shared__ float s_dot[8], s_hh[8], s_kk[8];
  const int tok = static_cast<int>(blockIdx.x), key = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const uint2* const kv = local_kv + static_cast<int64_t>(tok) * local;
  if (key == 4) {
    uint2* const value = exchanged_value(exchange, num_tokens, tok, h4);
    for (int d = tid; d < h4; d += 256) {
      const int col = 4 * h4 + d - first;
      value[d] = (col >= 0 && col < local) ? __ldg(kv + col) : make_uint2(0u, 0u);
    }
    return;
  }

  const float4* const h_row = hidden + static_cast<int64_t>(tok) * 4 * h4;
  const int end = min(first + local, (key + 1) * h4);
  float dot = 0.0f, hh = 0.0f, kk = 0.0f;
  for (int col = max(first, key * h4) + tid; col < end; col += 256) {
    const float4 h = __ldg(h_row + col), q = __ldg(q_weight + col), w = __ldg(k_weight + col);
    const uint2 raw = __ldg(kv + col - first);
    const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    dot = fmaf(h.x * (q.x * w.x), k0.x, fmaf(h.y * (q.y * w.y), k0.y, dot));
    dot = fmaf(h.z * (q.z * w.z), k1.x, fmaf(h.w * (q.w * w.w), k1.y, dot));
    hh = fmaf(h.x, h.x, fmaf(h.y, h.y, fmaf(h.z, h.z, fmaf(h.w, h.w, hh))));
    kk = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, fmaf(k1.y, k1.y, kk))));
  }
  const float dot_sum = v41_block_reduce_sum<8>(dot, s_dot);
  const float hh_sum = v41_block_reduce_sum<8>(hh, s_hh);
  const float kk_sum = v41_block_reduce_sum<8>(kk, s_kk);
  if (tid == 0) {
    exchange[static_cast<int64_t>(tok) * 4 + key] =
        make_uint4(__float_as_uint(dot_sum), __float_as_uint(hh_sum), __float_as_uint(kk_sum), 0u);
  }
}

__global__ __launch_bounds__(256, 4) void v41_engram_gate_fp32_kernel(
    float4* __restrict__ hidden, uint4* __restrict__ exchange, int num_tokens, int h4, float eps) {
  const int tok = static_cast<int>(blockIdx.x), key = static_cast<int>(blockIdx.y);
  const uint4 sums = __ldg(exchange + static_cast<int64_t>(tok) * 4 + key);
  const float width = static_cast<float>(4 * h4), inv_h = 1.0f / width;
  const float rstd = rsqrtf(__uint_as_float(sums.y) * inv_h + eps) *
                     rsqrtf(__uint_as_float(sums.z) * inv_h + eps);
  const float scaled = (__uint_as_float(sums.x) * rstd) * rsqrtf(width);
  const float gate = v41_sigmoid_f32(copysignf(sqrtf(fmaxf(fabsf(scaled), 1e-6f)), scaled));

  const uint2* const value = exchanged_value(exchange, num_tokens, tok, h4);
  float4* const h_row = hidden + (static_cast<int64_t>(tok) * 4 + key) * h4;
  for (int d = static_cast<int>(threadIdx.x); d < h4; d += 256) {
    const uint2 raw = __ldg(value + d);
    const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    const float4 h = h_row[d];
    h_row[d] = make_float4(fmaf(gate, v0.x, h.x), fmaf(gate, v0.y, h.y), fmaf(gate, v1.x, h.z),
                           fmaf(gate, v1.y, h.w));
  }
}

bool invalid(const OnecatNgramGateDesc* d) {
  return !d->key || !d->hidden_inout_fp32 || d->hidden_size <= 0 || (d->hidden_size & 3) != 0;
}

}  // namespace

extern "C" {

OnecatStatus onecat_ngram_embed_gate_sums_fp32(const OnecatNgramGateDesc* desc,
                                               OnecatStream stream) {
  constexpr const char* kWhat = "onecat_ngram_embed_gate_sums_fp32";
  if (desc != nullptr && desc->num_tokens <= 0) return ONECAT_OK;
  if (desc == nullptr || invalid(desc) || !desc->q_weight_fp32 || !desc->k_weight_fp32 ||
      !desc->out_gated || desc->first_col < 0 || desc->local_cols <= 0 ||
      ((desc->first_col | desc->local_cols) & 3) != 0) {
    onecat::detail::set_last_error("onecat_ngram_embed_gate_sums_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, kWhat);
  v41_engram_gate_sums_kernel<<<dim3(static_cast<unsigned>(desc->num_tokens), 5u), 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      reinterpret_cast<const float4*>(desc->hidden_inout_fp32),
      static_cast<const uint2*>(desc->key), reinterpret_cast<const float4*>(desc->q_weight_fp32),
      reinterpret_cast<const float4*>(desc->k_weight_fp32), static_cast<uint4*>(desc->out_gated),
      desc->num_tokens, desc->hidden_size >> 2, desc->first_col >> 2, desc->local_cols >> 2);
  return onecat::detail::check_cuda(cudaGetLastError(), kWhat);
}

OnecatStatus onecat_ngram_embed_gate_fp32(const OnecatNgramGateDesc* desc, OnecatStream stream) {
  constexpr const char* kWhat = "onecat_ngram_embed_gate_fp32";
  if (desc != nullptr && desc->num_tokens <= 0) return ONECAT_OK;
  if (desc == nullptr || invalid(desc)) {
    onecat::detail::set_last_error("onecat_ngram_embed_gate_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, kWhat);
  v41_engram_gate_fp32_kernel<<<dim3(static_cast<unsigned>(desc->num_tokens), 4u), 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      reinterpret_cast<float4*>(desc->hidden_inout_fp32),
      static_cast<uint4*>(const_cast<void*>(desc->key)), desc->num_tokens, desc->hidden_size >> 2,
      desc->eps);
  return onecat::detail::check_cuda(cudaGetLastError(), kWhat);
}

}  // extern "C"
