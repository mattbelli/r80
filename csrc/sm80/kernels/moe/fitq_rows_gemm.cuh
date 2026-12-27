// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 2.0 SM80 GEMM of the prompt steps: a block multiplies up to 64 rows of an
// expert with 16 tiles of outputs per step of inputs. Gate and up read the same rows, so a block
// takes 8 tiles of either. Long stages, because the warps of a block wait for each other at every
// one, and two blocks per SM, because one leaves its units idle half of the time.
#pragma once

#include "fitq_gemm.cuh"

namespace onecat::fitq::detail {

// Pair: gate and up. Otherwise down, whose results are 16-bit words (fitq_words.cuh).
template <int K, int N, bool Pair, Code C>
struct RowsShape {
  using Spec = CodeSpec<C>;
  static constexpr Code kCode = C;
  static constexpr int kK = K;
  static constexpr int kN = N;
  static constexpr bool kPair = Pair;
  static constexpr int kProjections = 1;  // a block's number does not name one
  static constexpr int kStrideProjs = Pair ? 2 : 1;
  static constexpr int kTileRows = kPrefillTileRows;
  static constexpr int kWarps = 8;
  static constexpr int kThreads = 32 * kWarps;
  static constexpr int kOccupancy = 2;
  static constexpr int kInputs = 128;  // of a stage
  static constexpr int kSteps = kInputs / 16;
  static constexpr int kUnits = kInputs / 16;  // of 16 bytes: a row in a stage
  static constexpr int kStages = 3;
  static constexpr int kTileBytes = Spec::kTileBytes;
  static constexpr int kPieces = Pair ? 2 : 1;  // of a step: neighbouring tiles
  static constexpr int kPieceTiles = 2 * kWarps / kPieces;
  static constexpr int kChunks = K / kInputs;
  static constexpr int kColBlocks = N / (16 * kPieceTiles);
  static constexpr int kTilesN = N / 16;
  static constexpr int64_t kOpRowBytes = op_row_bytes(K);
  static constexpr int64_t kPosOpBytes = int64_t(kStrideProjs) * kOpRowBytes;
  static constexpr uint32_t kStageW = kTileRows * kInputs;
  static constexpr uint32_t kStageBytes = kStageW + kSteps * 2 * kWarps * kTileBytes;
  static constexpr int kSmemBytes = kStages * kStageBytes;
  static_assert(K % kInputs == 0 && N % (16 * kPieceTiles) == 0 && kChunks >= kStages - 1);
  static_assert(!Pair || N / kColBlocks == 128);
};

// Experts that are `missing` blocks of 128 narrower than the launch have fewer outputs of gate and
// up, and fewer inputs of down.
template <class S>
__device__ __forceinline__ constexpr int tiles_of_outputs(int missing) {
  return S::kTilesN - (S::kPair ? 128 / 16 * missing : 0);
}

template <class S>
__device__ __forceinline__ constexpr int stages_of_inputs(int missing) {
  return S::kChunks - (S::kPair ? 0 : 128 / S::kInputs * missing);
}

// The copies of a thread: the rows and the weights of one stage after the other.
template <class S>
class StageLoader {
 public:
  // tiles_n: outputs of a matrix in tiles.
  __device__ __forceinline__ StageLoader(const GemmParams& p, const GemmItem& it,
                                         const int64_t* parts, uint32_t smem, int tiles_n)
      : smem_(smem), tid_(static_cast<int>(threadIdx.x)), advance_(S::kSteps * tiles_n * S::kTileBytes) {
#pragma unroll
    for (int j = 0; j < kRowCopies; ++j) {
      const int v = tid_ + j * S::kThreads, r = v / S::kUnits, u = v % S::kUnits;
      has_row_[j] = r < it.tile.z;
      const int64_t pos = int64_t(it.tile.y) + (has_row_[j] ? r : 0);
      row_src_[j] = reinterpret_cast<const char*>(p.operand + operand_row_offset<S>(p, pos, 0)) + u * 16;
      row_dst_[j] = smem + r * S::kInputs + (u ^ (r % S::kUnits)) * 16;
    }
#pragma unroll
    for (int j = 0; j < kCopies; ++j) {
      const int v = tid_ + j * S::kThreads, at = v < kWeightUnits ? v : 0, piece = at / kPieceUnits;
      const int64_t tiles = int64_t(piece / S::kPieces) * tiles_n + int64_t(it.cb) * S::kPieceTiles;
      src_[j] = static_cast<const char*>(untagged(parts[piece % S::kPieces * 3])) +
                tiles * S::kTileBytes + (at % kPieceUnits) * 16;
    }
  }

  __device__ __forceinline__ void next() {
#pragma unroll
    for (int j = 0; j < kRowCopies; ++j) {
      if (has_row_[j]) copy16_to(row_dst_[j] + stage_, row_src_[j], 16);
      row_src_[j] += S::kInputs;
    }
#pragma unroll
    for (int j = 0; j < kCopies; ++j) {
      const int unit = tid_ + j * S::kThreads;
      if ((j + 1) * S::kThreads <= kWeightUnits || unit < kWeightUnits) {
        copy16_to(smem_ + S::kStageW + unit * 16 + stage_, src_[j], 16);
        src_[j] += advance_;
      }
    }
    stage_ = next_stage<S>(stage_);
  }

 private:
  static constexpr int kPieceUnits = S::kPieceTiles * S::kTileBytes / 16;
  static constexpr int kWeightUnits = S::kSteps * S::kPieces * kPieceUnits;
  static constexpr int kRowCopies = (S::kTileRows * S::kUnits + S::kThreads - 1) / S::kThreads;
  static constexpr int kCopies = (kWeightUnits + S::kThreads - 1) / S::kThreads;
  const char* row_src_[kRowCopies];
  const char* src_[kCopies];
  uint32_t row_dst_[kRowCopies];
  uint32_t smem_, stage_ = 0;
  int tid_, advance_;
  bool has_row_[kRowCopies];
};

// The results of gate and up as FP32: [assignment][gate, up][N].
template <class S, int kG>
__device__ __forceinline__ void store_pair(const GemmParams& p, const GemmItem& it,
                                           const int64_t* parts, const int (&acc)[2][kG][4]) {
  const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
  const int col = (it.cb * S::kPieceTiles + warp) * 16 + (lane >> 2);
  float size[2][2];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int c = 0; c < 2; ++c)
      size[j][c] = fabsf(__half2float(__ldg(reinterpret_cast<const __half*>(parts[j * 3 + 2]) + col + 8 * c)));
#pragma unroll
  for (int g = 0; g < kG; ++g)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int r = 8 * g + 2 * (lane & 3) + c;
      if (r >= it.tile.z) continue;
      const int64_t pos = int64_t(it.tile.y) + r;
      const int64_t tok = int64_t(p.table[RouteLayout::sorted_offset() + pos] / served_top_k(S::kK));
      const float offset = S::Spec::kCentre * *reinterpret_cast<const float*>(p.operand + tok * S::kOpRowBytes + S::kK);
      const float scale = __fmul_rn(p.unscale[tok * 3], p.unit);
      float* const out = p.out + pos * 2 * S::kN + col;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        out[j * S::kN] = (static_cast<float>(acc[j][g][c]) - offset) * __fmul_rn(scale, size[j][0]);
        out[j * S::kN + 8] = (static_cast<float>(acc[j][g][2 + c]) - offset) * __fmul_rn(scale, size[j][1]);
      }
    }
}

// The results of down as words: eight bytes take the outputs m, m + 8, m + 16 and m + 24.
template <class S, int kG>
__device__ __forceinline__ void store_words(const GemmParams& p, const GemmItem& it,
                                            const int (&acc)[2][kG][4]) {
  const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
  unsigned char* const out = reinterpret_cast<unsigned char*>(p.out) +
                             (it.cb * S::kPieceTiles + 2 * warp) * 32 + (lane >> 2) * 8;
#pragma unroll
  for (int g = 0; g < kG; ++g)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int r = 8 * g + 2 * (lane & 3) + c;
      if (r >= it.tile.z) continue;
      const int64_t pos = int64_t(it.tile.y) + r;
      const uint2 fit = *reinterpret_cast<const uint2*>(p.operand + pos * S::kPosOpBytes + word_fit_offset(S::kK));
      uint32_t t[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        t[i] = static_cast<uint32_t>(acc[i >> 1][g][2 * (i & 1) + c]) * fit.x + fit.y;
      *reinterpret_cast<uint2*>(out + pos * S::kN * 2) =
          make_uint2(__byte_perm(t[0], t[1], 0x7632), __byte_perm(t[2], t[3], 0x7632));
    }
}

template <class S, int kG>
__device__ __forceinline__ void run_rows_tile(const GemmParams& p, const GemmItem& it, uint32_t smem) {
  const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
  const int64_t* const parts = p.pointers + int64_t(it.tile.x) * 9 + (S::kPair ? 0 : 6);
  const int missing = missing_blocks(it.trellis);
  StageLoader<S> loader(p, it, parts, smem, tiles_of_outputs<S>(missing));

  int acc[2][kG][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int g = 0; g < kG; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[j][g][i] = 0;

  // Tile j of a warp: of gate and of up, or two neighbours of down.
  const TileDecoder<S::kCode> decoder(smem + S::kStageW + (S::kPair ? warp : 2 * warp) * S::kTileBytes, lane);
  constexpr uint32_t kNextTile = (S::kPair ? S::kWarps : 1) * S::kTileBytes;
  constexpr uint32_t kNextStep = 2 * S::kWarps * S::kTileBytes;
  const int row = lane & 7, half = (lane >> 3) & 1;
  const uint32_t rows = smem + row * S::kInputs;

#pragma unroll
  for (int s = 0; s < S::kStages - 1; ++s) {
    loader.next();
    copy_commit();
  }
  uint32_t read = 0;
  const int chunks = stages_of_inputs<S>(missing);
  for (int chunk = 0; chunk < chunks; ++chunk) {
    copy_wait<S::kStages - 2>();
    __syncthreads();
    if (chunk + S::kStages - 1 < chunks) loader.next();
    copy_commit();
#pragma unroll
    for (int s = 0; s < S::kSteps; s += 2) {
      uint32_t a[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          decoder.decode(read + (s + h) * kNextStep + j * kNextTile, a[j][2 * h], a[j][2 * h + 1]);
      const uint32_t unit = static_cast<uint32_t>(((s + half) ^ row) * 16);
#pragma unroll
      for (int g = 0; g + 1 < kG; g += 2) {
        uint32_t b[4];
        ldmatrix4_at(rows + read + (g + (lane >> 4)) * 8 * S::kInputs + unit, b);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          mma_u8s8(a[j], b[0], b[1], acc[j][g]);
          mma_u8s8(a[j], b[2], b[3], acc[j][g + 1]);
        }
      }
      if constexpr (kG % 2 == 1) {
        uint32_t b[2];
        ldmatrix2_at(rows + read + (kG - 1) * 8 * S::kInputs + unit, b);
#pragma unroll
        for (int j = 0; j < 2; ++j) mma_u8s8(a[j], b[0], b[1], acc[j][kG - 1]);
      }
    }
    read = next_stage<S>(read);
  }
  if constexpr (S::kPair) store_pair<S>(p, it, parts, acc);
  else store_words<S>(p, it, acc);
}

template <class S>
__device__ __forceinline__ void run_rows_item(const GemmParams& p, const GemmItem& it) {
  extern __shared__ __align__(16) unsigned char gemm_shared[];
  const uint32_t smem = smem_address(gemm_shared);
  switch ((it.tile.z + 7) >> 3) {
#define FITQ_GROUPS(G)                \
  case G:                             \
    run_rows_tile<S, G>(p, it, smem); \
    break;
    FITQ_GROUPS(1) FITQ_GROUPS(2) FITQ_GROUPS(3) FITQ_GROUPS(4)
    FITQ_GROUPS(5) FITQ_GROUPS(6) FITQ_GROUPS(7) FITQ_GROUPS(8)
#undef FITQ_GROUPS
    default:
      break;
  }
}

template <int K, int N, bool Pair>
struct MixedRows {
  template <Code C>
  using Of = RowsShape<K, N, Pair, C>;
  using Largest = Of<Code::kT4>;
};

// Gate and up of an expert have one code.
template <class M>
__global__ void __launch_bounds__(M::Largest::kThreads, M::Largest::kOccupancy)
    fitq_mixed_rows_kernel(GemmParams p) {
  GemmItem it;
  if (!this_item<typename M::Largest>(p, &it)) return;
  if (M::Largest::kPair && it.cb >= M::Largest::kColBlocks - missing_blocks(it.trellis)) return;
  switch (tagged_code(it.trellis)) {
#define FITQ_CODE(C)                                  \
  case C:                                             \
    run_rows_item<typename M::template Of<C>>(p, it); \
    break;
    FITQ_CODE(Code::kFq2)
    FITQ_CODE(Code::kFq2p5)
    FITQ_CODE(Code::kFq3)
    FITQ_CODE(Code::kT3p5)
    FITQ_CODE(Code::kT4)
#undef FITQ_CODE
    default:
      break;
  }
}

template <class M>
OnecatStatus launch_mixed_rows(const GemmParams& p, int64_t max_tiles, int dev, cudaStream_t stream) {
  using S = typename M::Largest;
  const OnecatStatus st = allow_shared_memory<S>(fitq_mixed_rows_kernel<M>, dev);
  return st != ONECAT_OK ? st : launch_items<S>(fitq_mixed_rows_kernel<M>, p, max_tiles, stream);
}

}  // namespace onecat::fitq::detail
