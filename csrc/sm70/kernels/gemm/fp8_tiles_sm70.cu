// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Volta SM70 linear for E4M3 matrices with a scale per row and 32 columns.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"
#include "fp8_tiles_kernels.cuh"

#include <algorithm>
#include <cstdint>

namespace onecat::fp8_tiles {
namespace {

bool aligned(const void* p, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0u;
}

int fail(const char* what, int index) {
  onecat::detail::set_last_error("onecat_gemm_fp8_tiles: %s (part %d)", what, index);
  return 0;
}

// Fills `out` and returns the number of CTAs per block of tokens, or 0 with the last error
// set. A CTA takes `per_cta` tiles.
int build_params(const OnecatGemmFp8TilesDesc& d, int per_cta, Params* out) {
  if (d.num_parts < 1 || d.num_parts > ONECAT_FP8_TILES_MAX_PARTS)
    return fail("bad number of parts", d.num_parts);
  int ctas = 0;
  for (int i = 0; i < d.num_parts; ++i) {
    const OnecatFp8TilesPart& q = d.parts[i];
    if (q.n < kRows || q.n % kRows != 0 || q.k < kCols || q.k % kCols != 0)
      return fail("n must be a multiple of 32 and k of 64", i);
    if (q.op < ONECAT_FP8_TILES_PLAIN || q.op > ONECAT_FP8_TILES_PAIR_SUM)
      return fail("unknown operation", i);
    if (q.code != ONECAT_FP8_TILES_E4M3 && q.code != ONECAT_FP8_TILES_E2M3)
      return fail("unknown code", i);
    const bool pairs = q.op != ONECAT_FP8_TILES_PLAIN;
    const int outputs = pairs ? q.n / 2 : q.n;
    const int64_t ldx = q.input_stride > 0 ? q.input_stride : q.k;
    const int64_t ldo = q.output_stride > 0 ? q.output_stride : outputs;
    if (!q.input || !q.tiles || !q.output || !aligned(q.input, 16) || !aligned(q.tiles, 16))
      return fail("null or unaligned pointer", i);
    if (ldx < q.k || ldx % 8 != 0 || ldo < outputs) return fail("bad stride", i);
    const bool fp32 = q.out_dtype == ONECAT_DTYPE_FP32;
    if ((!fp32 && q.out_dtype != ONECAT_DTYPE_FP16) || (fp32 && q.add_to_output != 0))
      return fail("unsupported output", i);
    const int tiles = q.n / kRows;
    out->parts[i] = PartK{static_cast<const half*>(q.input),
                          static_cast<const uint4*>(q.tiles),
                          q.output,
                          ldx,
                          ldo,
                          q.k / kCols,
                          tiles,
                          ctas,
                          (q.op == ONECAT_FP8_TILES_SWIGLU ? kSwiglu : 0) |
                              (q.op == ONECAT_FP8_TILES_PAIR_SUM ? kPairSum : 0) |
                              (q.add_to_output != 0 ? kAdd : 0) | (fp32 ? kFp32 : 0) |
                              (q.code == ONECAT_FP8_TILES_E2M3 ? kSixBits : 0)};
    ctas += (tiles + per_cta - 1) / per_cta;
  }
  out->num_parts = d.num_parts;
  out->m = d.m;
  return ctas;
}

}  // namespace
}  // namespace onecat::fp8_tiles

extern "C" OnecatStatus onecat_gemm_fp8_tiles(const OnecatGemmFp8TilesDesc* desc,
                                              OnecatStream stream) {
  using namespace onecat::fp8_tiles;
  if (desc == nullptr || desc->m < 0) {
    onecat::detail::set_last_error("onecat_gemm_fp8_tiles: bad descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  constexpr int kDecodeTokens = 64;
  constexpr int kSms = 80;
  constexpr int kWarps = 8;
  const bool decode = desc->m <= kDecodeTokens;
  Params p{};
  const int ctas = build_params(*desc, decode ? 1 : kWarps, &p);
  if (ctas == 0) return ONECAT_ERR_INVALID_ARG;
  if (!decode) return launch_prefill<kWarps, 8>(p, ctas, cu);
  if (desc->m > 8) return launch_decode<kWarps, 2>(p, ctas, cu);
  // A tile without room waits until another one is done: more than two per SM get a smaller kernel.
  return ctas > 2 * kSms ? launch_decode_many<kWarps>(p, ctas, cu)
                         : launch_decode<kWarps, 1>(p, ctas, cu);
}

extern "C" OnecatStatus onecat_gemm_fp8_tiles_prepare(void* tiles, int32_t n, int32_t k,
                                                      OnecatFp8TilesCode code,
                                                      OnecatStream stream) {
  using namespace onecat::fp8_tiles;
  if (tiles == nullptr || !aligned(tiles, 16) || n < 0 || k < 0 || n % kRows != 0 ||
      k % kCols != 0 || (code != ONECAT_FP8_TILES_E4M3 && code != ONECAT_FP8_TILES_E2M3)) {
    onecat::detail::set_last_error("onecat_gemm_fp8_tiles_prepare: bad tiles, n, k or code");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t blocks = static_cast<int64_t>(n / kRows) * (k / kCols);
  if (blocks == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>(blocks, 4096));
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  uint4* const at = static_cast<uint4*>(tiles);
  if (code == ONECAT_FP8_TILES_E2M3) {
    fp8_tiles_prepare_kernel<E2M3><<<grid, 32 * E2M3::kCodeVecs, 0, cu>>>(at, blocks);
  } else {
    fp8_tiles_prepare_kernel<E4M3><<<grid, 32 * E4M3::kCodeVecs, 0, cu>>>(at, blocks);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_gemm_fp8_tiles_prepare");
}
