// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Ampere SM80 linear for E4M3 matrices with a scale per row and 32 columns.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"
#include "fp8_gemm_common.cuh"
#include "fp8_tiles_int8.cuh"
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
    const bool block32 = q.code == ONECAT_FP8_TILES_E4M3_BLOCK32;
    if (q.code != ONECAT_FP8_TILES_E4M3 && q.code != ONECAT_FP8_TILES_E2M3 && !block32)
      return fail("unknown code", i);
    if (block32 != (d.parts[0].code == ONECAT_FP8_TILES_E4M3_BLOCK32))
      return fail("E4M3_BLOCK32 only goes with itself", i);
    if (block32 && (!q.scales || !aligned(q.scales, 8))) return fail("null or unaligned scales", i);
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
                          static_cast<const char*>(q.tiles),
                          q.output,
                          ldx,
                          ldo,
                          q.k / kCols,
                          tiles,
                          ctas,
                          (q.op == ONECAT_FP8_TILES_SWIGLU ? kSwiglu : 0) |
                              (q.op == ONECAT_FP8_TILES_PAIR_SUM ? kPairSum : 0) |
                              (q.add_to_output != 0 ? kAdd : 0) | (fp32 ? kFp32 : 0) |
                              (q.code == ONECAT_FP8_TILES_E2M3 ? kSixBits : 0),
                          block32 ? static_cast<const float*>(q.scales) : nullptr};
    ctas += (tiles + per_cta - 1) / per_cta;
  }
  out->num_parts = d.num_parts;
  out->m = d.m;
  return ctas;
}

// With fewer blocks than SMs every block needs more reads in flight.
constexpr int kFewBlocks = 108;

template <bool Block32>
OnecatStatus launch_short(const Params& p, int ctas, int dev, cudaStream_t cu) {
  if (p.m <= 8) {
    return ctas <= kFewBlocks ? launch_decode<8, 3, 1, Block32>(p, ctas, dev, cu)
                              : launch_decode<4, 3, 1, Block32>(p, ctas, dev, cu);
  }
  return ctas * ((p.m + 15) / 16) <= kFewBlocks ? launch_decode<8, 3, 2, Block32>(p, ctas, dev, cu)
                                                : launch_decode<4, 3, 2, Block32>(p, ctas, dev, cu);
}

// ---- In whole numbers ----

constexpr int kInt8Tiles = 4;    // and warps per CTA
constexpr int kInt8Stages = 3;
constexpr int kInt8Groups = 15;  // of 8 tokens per CTA at most: 16 would not fit the registers
constexpr int kInt8PerSm = 2;

int part_shift(int columns) {
  int shift = 0;
  while (shift <= kMostPartShift && columns != kCols << shift) ++shift;
  return shift <= kMostPartShift ? shift : -1;
}

struct CodesRoom {
  size_t steps;  // where they begin, behind the codes
  size_t units;
  size_t bytes;
};

CodesRoom codes_room(int k, int m, int shift) {
  CodesRoom r{};
  r.steps = static_cast<size_t>(m) * k;
  r.units = r.steps + static_cast<size_t>((m + 1) / 2) * parts_of(k / kCols, shift) * 16;
  r.bytes = (r.units + static_cast<size_t>(m) * 4 + 15) / 16 * 16;
  return r;
}

// Adds the numbers of part `i` to what the two launches get. False with the last error set.
bool add_int8_part(const OnecatGemmFp8TilesInt8Desc& d, int i, Int8Params* out, PrepareK* work) {
  const OnecatFp8TilesPart& q = d.base.parts[i];
  const OnecatFp8TilesInt8Part& w = d.parts[i];
  const PartK& part = out->base.parts[i];
  const int m = d.base.m, shift = part_shift(w.input_columns);
  if (q.code != ONECAT_FP8_TILES_E2M3 || q.k > ONECAT_FP8_TILES_INT8_MAX_K || shift < 0)
    return fail("INT8 takes E2M3 with k <= 8192 and 64, 128, 256 or 512 input columns", i) != 0;
  if (!w.weights || !w.codes || !aligned(w.weights, 16) || !aligned(w.codes, 16))
    return fail("INT8 work memory is null or unaligned", i) != 0;
  if (!aligned(q.output, 16) || part.ldo % (q.out_dtype == ONECAT_DTYPE_FP32 ? 4 : 8) != 0)
    return fail("INT8 writes whole 16 bytes", i) != 0;
  const CodesRoom room = codes_room(q.k, m, shift);
  char* const codes = static_cast<char*>(w.codes);
  float2* const steps = reinterpret_cast<float2*>(codes + room.steps);
  float* const units = reinterpret_cast<float*>(codes + room.units);
  uint4* const weights = static_cast<uint4*>(w.weights);
  float* const row_units =
      reinterpret_cast<float*>(static_cast<char*>(w.weights) + static_cast<size_t>(q.n) * q.k);
  out->inputs[i] =
      CodesK{weights, row_units, reinterpret_cast<const uint4*>(codes), steps, units, shift};
  if (w.weights_ready == 0) {
    work->weights[work->num_weights++] = WeightsK{reinterpret_cast<const char*>(part.tiles),
                                                  weights, row_units, part.num_tiles, part.blocks};
  }
  for (int j = 0; j < i; ++j) {
    if (d.parts[j].codes != w.codes) continue;
    const PartK& other = out->base.parts[j];
    if (other.x != part.x || other.ldx != part.ldx || other.blocks != part.blocks ||
        out->inputs[j].part_shift != shift)
      return fail("INT8 parts share the room for different inputs", i) != 0;
    return true;
  }
  work->inputs[work->num_inputs++] = InputsK{
      part.x, part.ldx, reinterpret_cast<uint4*>(codes), steps, units, m, part.blocks, shift};
  return true;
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
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  // Reading the weights once per 16 tokens beats the 64-token blocks until compute, not
  // memory, dominates.
  constexpr int kDecodeTokens = 256;
  constexpr int kPrefillWarps = 8;
  const bool decode = desc->m <= kDecodeTokens;
  Params p{};
  const int ctas = build_params(*desc, decode ? 1 : kPrefillWarps, &p);
  if (ctas == 0) return ONECAT_ERR_INVALID_ARG;
  const bool block32 = desc->parts[0].code == ONECAT_FP8_TILES_E4M3_BLOCK32;
  if (block32 && !decode) {
    onecat::detail::set_last_error("onecat_gemm_fp8_tiles: E4M3_BLOCK32 takes at most %d tokens",
                                   kDecodeTokens);
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!decode) {
    if (ctas * ((desc->m + 63) / 64) >= 2 * kFewBlocks)
      return launch_prefill<kPrefillWarps, 3, 8>(p, ctas, dev, cu);
    // Small matrices: a quarter of the work in a block, or most of the card would have none.
    return launch_prefill<kPrefillWarps / 2, 3, 4>(p, build_params(*desc, kPrefillWarps / 2, &p),
                                                   dev, cu);
  }
  return block32 ? launch_short<true>(p, ctas, dev, cu) : launch_short<false>(p, ctas, dev, cu);
}

extern "C" OnecatStatus onecat_gemm_fp8_tiles_int8_bytes(int32_t n, int32_t k, int32_t m,
                                                         int32_t input_columns,
                                                         size_t* weight_bytes,
                                                         size_t* code_bytes) {
  using namespace onecat::fp8_tiles;
  const int shift = part_shift(input_columns);
  if (n < 0 || n % kRows != 0 || k < 0 || k % kCols != 0 || k > ONECAT_FP8_TILES_INT8_MAX_K ||
      m < 0 || shift < 0 || !weight_bytes || !code_bytes) {
    onecat::detail::set_last_error("onecat_gemm_fp8_tiles_int8_bytes: bad n, k, m or columns");
    return ONECAT_ERR_INVALID_ARG;
  }
  *weight_bytes = (static_cast<size_t>(n) * k + static_cast<size_t>(n) * 4 + 15) / 16 * 16;
  *code_bytes = codes_room(k, m, shift).bytes;
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_gemm_fp8_tiles_int8(const OnecatGemmFp8TilesInt8Desc* desc,
                                                   OnecatStream stream) {
  using namespace onecat::fp8_tiles;
  if (desc == nullptr || desc->base.m < 0) {
    onecat::detail::set_last_error("onecat_gemm_fp8_tiles_int8: bad descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->base.m == 0) return ONECAT_OK;
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  Int8Params p{};
  PrepareK work{};
  const int ctas = build_params(desc->base, kInt8Tiles, &p.base);
  if (ctas == 0) return ONECAT_ERR_INVALID_ARG;
  for (int i = 0; i < p.base.num_parts; ++i)
    if (!add_int8_part(*desc, i, &p, &work)) return ONECAT_ERR_INVALID_ARG;
  int grid = work.num_inputs * ((p.base.m + kPrepareRows - 1) / kPrepareRows);
  for (int i = 0; i < work.num_weights; ++i) grid += work.weights[i].num_tiles;
  fp8_tiles_prepare_int8_kernel<<<static_cast<unsigned int>(grid), kPrepareWarps * 32, 0, cu>>>(
      work);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return launch_int8<kInt8Tiles, kInt8Stages, kInt8Groups, kInt8PerSm>(p, ctas, dev, cu);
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

extern "C" OnecatStatus onecat_gemm_fp8_tiles_from_rows(const void* codes, void* tiles, int32_t n,
                                                        int32_t k, OnecatStream stream) {
  using namespace onecat::fp8_tiles;
  if (codes == nullptr || tiles == nullptr || codes == tiles || !aligned(tiles, 16) || n < 0 ||
      k < 0 || n % kRows != 0 || k % kCols != 0) {
    onecat::detail::set_last_error("onecat_gemm_fp8_tiles_from_rows: bad codes, tiles, n or k");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t vecs = static_cast<int64_t>(n) * k / 16;
  if (vecs == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  const unsigned int grid = static_cast<unsigned int>(std::min<int64_t>((vecs + 255) / 256, 65535));
  fp8_tiles_from_rows_kernel<<<grid, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const uint8_t*>(codes), static_cast<uint4*>(tiles), k / 16, vecs);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_gemm_fp8_tiles_from_rows");
}

namespace onecat::sm70::fp8_detail {

OnecatStatus launch_fp8_block32_tiles_unpack(const void* tiles, const float* scales, half* out,
                                             int n, int k, cudaStream_t stream) {
  using namespace onecat::fp8_tiles;
  const int num_tiles = n / kRows;
  const dim3 grid(static_cast<unsigned int>((num_tiles + 3) / 4), static_cast<unsigned int>(k / 32));
  fp8_tiles_unpack_kernel<<<grid, 128, 0, stream>>>(static_cast<const uint4*>(tiles), scales, out,
                                                    num_tiles, k / 16);
  return onecat::detail::check_cuda(cudaGetLastError(), "fp8_tiles_unpack_kernel");
}

}  // namespace onecat::sm70::fp8_detail
