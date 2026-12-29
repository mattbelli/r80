// SPDX-License-Identifier: Apache-2.0
// r80 — L2 Speculative Decoding: how sure DSpark is that each of its drafts will hold. Zero getenv,
// lmem == 0, no wait for other cards, CUDA-graph safe.

#include "../common/sm70_common.cuh"

namespace {

// One block per draft. The head reads the row's hidden state as it is in front of the final norm, that is
// the sum of its four copies by `pre`, and the Markov embedding of the word before the draft.
__global__ __launch_bounds__(256, 4) void draft_certainty_kernel(
    const float4* __restrict__ hidden, const float4* __restrict__ pre, const uint2* __restrict__ markov_embed,
    const float4* __restrict__ weight, const int32_t* __restrict__ input_tokens, const int32_t* __restrict__ drafts,
    float* __restrict__ out, int rows_per_seq, int steps, int hidden4, int rank4, int full_vocab) {
  __shared__ float s_dot[8];
  const int tid = static_cast<int>(threadIdx.x), draft = static_cast<int>(blockIdx.x);
  const int seq = draft / steps, step = draft % steps;
  const int64_t row = static_cast<int64_t>(seq) * rows_per_seq + step;
  const float4 p = pre[row];
  const float4* const copies = hidden + row * 4 * hidden4;
  float dot = 0.0f;
#pragma unroll 1  // unrolled it needs more than the 64 registers it may have, and spills
  for (int c = tid; c < hidden4; c += 256) {
    const float4 a = copies[c], b = copies[hidden4 + c], d = copies[2 * hidden4 + c], e = copies[3 * hidden4 + c];
    const float4 w = __ldg(weight + c);
    dot = fmaf(w.x, fmaf(p.w, e.x, fmaf(p.z, d.x, fmaf(p.y, b.x, p.x * a.x))), dot);
    dot = fmaf(w.y, fmaf(p.w, e.y, fmaf(p.z, d.y, fmaf(p.y, b.y, p.x * a.y))), dot);
    dot = fmaf(w.z, fmaf(p.w, e.z, fmaf(p.z, d.z, fmaf(p.y, b.z, p.x * a.z))), dot);
    dot = fmaf(w.w, fmaf(p.w, e.w, fmaf(p.z, d.w, fmaf(p.y, b.w, p.x * a.w))), dot);
  }
  int32_t word = step == 0 ? input_tokens[row] : drafts[draft - 1];
  if (word < 0 || word >= full_vocab) word = 0;  // as the Markov step reads it
  const uint2* const embed = markov_embed + static_cast<int64_t>(word) * rank4;
  for (int c = tid; c < rank4; c += 256) {
    const uint2 raw = __ldg(embed + c);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    const float4 w = __ldg(weight + hidden4 + c);
    dot = fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, b.x, fmaf(w.w, b.y, dot))));
  }
  const float score = onecat::sm70::block_reduce_sum<8>(dot, s_dot);
  if (tid == 0) out[draft] = 1.0f / (1.0f + expf(-score));
}

}  // namespace

extern "C" OnecatStatus onecat_spec_draft_certainty(
    const float* hidden_fp32, const float* pre_fp32, const void* markov_embed_fp16, const float* weight_fp32,
    const int32_t* input_tokens, const int32_t* draft_tokens, float* out_certainty, int32_t num_seqs,
    int32_t rows_per_seq, int32_t steps, int32_t hidden_size, int32_t rank_dim, int32_t full_vocab,
    OnecatStream stream) {
  constexpr const char* kWhat = "onecat_spec_draft_certainty";
  if (num_seqs == 0) return ONECAT_OK;
  if (!hidden_fp32 || !pre_fp32 || !markov_embed_fp16 || !weight_fp32 || !input_tokens || !draft_tokens ||
      !out_certainty || num_seqs < 0 || steps <= 0 || steps > rows_per_seq || hidden_size <= 0 ||
      (hidden_size & 3) != 0 || rank_dim <= 0 || (rank_dim & 3) != 0 || full_vocab <= 0) {
    onecat::detail::set_last_error("onecat_spec_draft_certainty: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, kWhat);
  const auto blocks = static_cast<unsigned>(num_seqs) * static_cast<unsigned>(steps);
  draft_certainty_kernel<<<blocks, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
      reinterpret_cast<const float4*>(hidden_fp32), reinterpret_cast<const float4*>(pre_fp32),
      static_cast<const uint2*>(markov_embed_fp16), reinterpret_cast<const float4*>(weight_fp32), input_tokens,
      draft_tokens, out_certainty, rows_per_seq, steps, hidden_size >> 2, rank_dim >> 2, full_vocab);
  return onecat::detail::check_cuda(cudaGetLastError(), kWhat);
}
