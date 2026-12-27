// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Ampere SM80 multi-projection SM8-G128 linear (one launch).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"
#include "sm8_multi_kernels.cuh"

#include <algorithm>
#include <cstdint>

namespace onecat::sm8 {
namespace {

bool aligned(const void* p, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0u;
}

int fail(const char* what, int index) {
  onecat::detail::set_last_error("onecat_gemm_sm8_multi: %s (index %d)", what,
                                 index);
  return 0;
}

}  // namespace

int build_params(const OnecatGemmSm8MultiDesc& d, bool decode,
                 MultiParams* out) {
  if (d.num_parts < 1 || d.num_parts > ONECAT_SM8_MAX_PARTS ||
      d.num_segments < 1 || d.num_segments > ONECAT_SM8_MAX_SEGMENTS) {
    return fail("bad part or segment count", d.num_segments);
  }
  for (int i = 0; i < d.num_parts; ++i) {
    const OnecatSm8Part& q = d.parts[i];
    const int64_t ldx = q.input_stride > 0 ? q.input_stride : q.k;
    if (!q.input || !q.weight || !q.scales) return fail("null part pointer", i);
    if (q.k < 128 || q.k % 128 != 0 || ldx < q.k || ldx % 8 != 0)
      return fail("part k must be a multiple of 128 and stride of 8", i);
    if (!aligned(q.input, 16) || !aligned(q.weight, 16) || !aligned(q.scales, 16))
      return fail("part pointers must be 16-byte aligned", i);
    out->parts[i] = PartK{static_cast<const half*>(q.input),
                          static_cast<const uint4*>(q.weight),
                          static_cast<const uint4*>(q.scales), ldx, q.k / 128};
  }
  int order[ONECAT_SM8_MAX_SEGMENTS];
  int work[ONECAT_SM8_MAX_SEGMENTS];
  bool dual[ONECAT_SM8_MAX_SEGMENTS];
  for (int i = 0; i < d.num_segments; ++i) {
    const OnecatSm8Segment& s = d.segments[i];
    if (!s.output || s.n < 1 || (s.output_stride > 0 && s.output_stride < s.n))
      return fail("bad segment output", i);
    if (s.num_parts < 1 || s.num_parts > 4 || s.first_part < 0 ||
        s.first_part + s.num_parts > d.num_parts)
      return fail("bad segment part range", i);
    if (s.act < 0 || s.act > 1 || (s.out_dtype != ONECAT_DTYPE_FP16 &&
                                   s.out_dtype != ONECAT_DTYPE_FP32))
      return fail("unsupported activation or output dtype", i);
    const PartK* const own = out->parts + s.first_part;
    dual[i] = decode && s.num_parts == 2 && own[0].x == own[1].x &&
              own[0].ldx == own[1].ldx && own[0].groups == own[1].groups;
    order[i] = i;
    work[i] = 0;
    for (int q = 0; q < (dual[i] ? 1 : s.num_parts); ++q)
      work[i] += own[q].groups;
  }
  std::stable_sort(order, order + d.num_segments,
                   [&](int a, int b) { return work[a] > work[b]; });
  int tiles = 0;
  for (int i = 0; i < d.num_segments; ++i) {
    const OnecatSm8Segment& s = d.segments[order[i]];
    const bool fp32 = s.out_dtype == ONECAT_DTYPE_FP32;
    const int64_t ldo = s.output_stride > 0 ? s.output_stride : s.n;
    const bool pair = aligned(s.output, fp32 ? 8 : 4) && ldo % 2 == 0;
    out->segs[i] = SegK{s.output,
                        ldo,
                        s.n,
                        s.first_part,
                        work[order[i]],
                        tiles,
                        (s.act == 1 ? kSegRelu2 : 0) | (fp32 ? kSegFp32 : 0) |
                            (pair ? kSegPair : 0) |
                            (dual[order[i]] ? kSegDual : 0)};
    constexpr int kAlign = PrefillShape<4, 2, 8>::kTiles;
    const int own = (s.n + 63) / 64;
    tiles += dual[order[i]] ? (s.n + 31) / 32
             : decode       ? own
                            : (own + kAlign - 1) / kAlign * kAlign;
  }
  out->num_segs = d.num_segments;
  out->m = d.m;
  out->limit = d.clamp_limit;
  return tiles;
}

}  // namespace onecat::sm8

extern "C" OnecatStatus onecat_gemm_sm8_multi(
    OnecatSession sess, const OnecatGemmSm8MultiDesc* desc,
    OnecatStream stream) {
  using namespace onecat::sm8;
  if (desc == nullptr || desc->m < 0) {
    onecat::detail::set_last_error("onecat_gemm_sm8_multi: bad descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  const int dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  // Reading the weights once per 16 tokens beats the 64-token prefill blocks until
  // compute, not HBM, dominates.
  constexpr int kDecodeTokens = 256;
  MultiParams p{};
  const int tiles = build_params(*desc, desc->m <= kDecodeTokens, &p);
  if (tiles == 0) return ONECAT_ERR_INVALID_ARG;
  // HBM is shared by bytes in flight. Large launches keep only what full bandwidth
  // needs, so small launches on another stream (MoE gate, GDP out) get a fair share;
  // a launch with few blocks takes twice the warps instead.
  constexpr int kFewBlocks = 64;
  if (desc->m <= 8) {
    return tiles <= kFewBlocks ? launch_decode<8, 4, 1>(p, tiles, dev, cu)
                               : launch_decode<4, 3, 1>(p, tiles, dev, cu);
  }
  if (desc->m <= kDecodeTokens) {
    return tiles * ((desc->m + 15) / 16) <= kFewBlocks
               ? launch_decode<8, 3, 2>(p, tiles, dev, cu)
               : launch_decode<4, 4, 2>(p, tiles, dev, cu);
  }
  return launch_prefill<4, 2, 8>(p, tiles, dev, cu);
}
