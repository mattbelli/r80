// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ clamped-ReLU^2 latent MoE: records, workspace plan and the
// trellis GEMM shared by both projections.
//   r = s_out2 H128(srow2 (Q2 @ H64(s_in2 relu2(s_out1 H64(srow1 (Q1 @ u))))))
// Both GEMMs take INT8 activations with one scale per 64 inputs. The first one
// runs its whole epilogue in shared memory and writes the second one's operand.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include "fitq_codec.cuh"
#include "fitq_common.cuh"
#include "fitq_gemm.cuh"
#include "fitq_relu2_epilogue.cuh"

#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>

namespace onecat::fitq::relu2 {

// One expert's rows for the first projection. rows == 0 marks an unused entry.
struct W1Tile {
  int64_t w_off;
  int64_t svh_off;
  int64_t isign_off;
  int32_t first;  // first operand row written for the second projection
  int32_t rows;
  int32_t inter;
  float unit;
  int16_t tok[8];  // token of each row (8-row tiles only)
  int32_t pad[2];
};
static_assert(sizeof(W1Tile) == 64);

// The same rows for the second projection, which spans hidden_size / 128 CTAs.
struct W2Tile {
  int64_t w_off;
  int64_t svh_off;
  int32_t first;
  int32_t rows;
  int32_t inter;
  float unit;
  int32_t slot[8];  // assignment of each row (8-row tiles only)
};
static_assert(sizeof(W2Tile) == 64);

// First projection CTA -> (tile, 128-column block).
constexpr uint32_t kNoItem = 0xFFFFFFFFu;
constexpr int kItemShift = 10;
constexpr uint32_t kItemMask = (1u << kItemShift) - 1u;

constexpr int kDecodeRows = 8;    // rows per tile while tokens <= kDecodeTokens
constexpr int kPrefillRows = 32;

template <Code C, int R, bool W1, int ST, int TPW>
struct Shape {
  using Spec = CodeSpec<C>;
  static constexpr Code kCode = C;
  static constexpr bool kW1 = W1;
  static constexpr int kRows = R;
  static constexpr int kGroups = R / 8;
  static constexpr int kStages = ST;
  static constexpr int kTPW = TPW;
  static constexpr int kWarps = 8 / TPW;
  static constexpr int kThreads = 32 * kWarps;
  static constexpr int kTile = Spec::kTileBytes;
  static constexpr int kRun = 4 * kTile;  // packed bytes: 16 columns x 64 inputs
  static constexpr int kWVecs = 8 * kRun / 16;
  static constexpr int kXVecs = R * 4;
  static constexpr int kWCopies = (kWVecs + kThreads - 1) / kThreads;
  static constexpr int kXCopies = (kXVecs + kThreads - 1) / kThreads;
  static constexpr uint32_t kStageW = R * kChunk;
  static constexpr uint32_t kStage = kStageW + kWVecs * 16;
  static constexpr uint32_t kRing = ST * kStage;
  static constexpr bool kTensorRotate = W1 && R > 8;
  static constexpr uint32_t kMat = R * kColBlock * (kTensorRotate ? 2 : 4);
  static constexpr uint32_t kSvh = kRing > kMat ? kRing : kMat;
  static constexpr uint32_t kSign = kSvh + kColBlock * 2;
  static constexpr uint32_t kMeta = kSign + 16;
  static_assert(kTile % 16 == 0 && kStage % 16 == 0);
  static constexpr int64_t smem(int64_t kmax) {
    return kMeta + R * 2 * meta_stride(kmax);
  }
};

// `slot_of(r)` gives the assignment of row r (second projection only).
template <int kG, class S, class Load, class SlotOf>
__device__ __forceinline__ void run_tile(const GemmArgs& p, const Block<S>& b,
                                         Load& load, const SlotOf& slot_of) {
  constexpr int TPW = S::kTPW;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int t2 = 2 * (lane & 3);

  float facc[TPW][kG][4];
#pragma unroll
  for (int j = 0; j < TPW; ++j)
#pragma unroll
    for (int g = 0; g < kG; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.0f;

  const TileDecoder<S::kCode> decoder(
      b.smem + S::kStageW + warp * TPW * S::kRun, lane);
  const int lr = lane & 7;
  const int lv = (lane >> 3) & 1;
  const int swz = (lr >> 1) & 3;
  const uint32_t b_row = b.smem + lr * 64;
  uint32_t sc_at = b.meta + t2 * b.meta_row;

  uint32_t read = 0;
  for (int chunk = 0; chunk < b.chunks; ++chunk) {
    detail::copy_wait<S::kStages - 2>();
    __syncthreads();
    if (chunk + S::kStages - 1 < b.chunks) load();
    detail::copy_commit();
    int acc[TPW][kG][4];
#pragma unroll
    for (int j = 0; j < TPW; ++j)
#pragma unroll
      for (int g = 0; g < kG; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][g][i] = 0;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      uint32_t a[TPW][4];
#pragma unroll
      for (int j = 0; j < TPW; ++j) {
        const uint32_t at = read + j * S::kRun + 2 * s * S::kTile;
        decoder.decode(at, a[j][0], a[j][1]);
        decoder.decode(at + S::kTile, a[j][2], a[j][3]);
      }
      const uint32_t vec = static_cast<uint32_t>(((2 * s + lv) ^ swz) * 16);
#pragma unroll
      for (int g = 0; g + 1 < kG; g += 2) {
        uint32_t x[4];
        detail::ldmatrix4_at(b_row + read + (g + (lane >> 4)) * 512 + vec, x);
#pragma unroll
        for (int j = 0; j < TPW; ++j) {
          detail::mma_u8s8(a[j], x[0], x[1], acc[j][g]);
          detail::mma_u8s8(a[j], x[2], x[3], acc[j][g + 1]);
        }
      }
      if constexpr (kG % 2 == 1) {
        uint32_t x[2];
        detail::ldmatrix2_at(b_row + read + (kG - 1) * 512 + vec, x);
#pragma unroll
        for (int j = 0; j < TPW; ++j)
          detail::mma_u8s8(a[j], x[0], x[1], acc[j][kG - 1]);
      }
    }
#pragma unroll
    for (int g = 0; g < kG; ++g) {
      const float s0 = ldsf(sc_at + 8 * g * b.meta_row);
      const float s1 = ldsf(sc_at + (8 * g + 1) * b.meta_row);
#pragma unroll
      for (int j = 0; j < TPW; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          facc[j][g][i] = fmaf(static_cast<float>(acc[j][g][i]),
                               (i & 1) ? s1 : s0, facc[j][g][i]);
    }
    sc_at += 4;
    read = (read + S::kStage == S::kRing) ? 0u : (read + S::kStage);
  }
  detail::copy_wait<0>();
  __syncthreads();

  if constexpr (!S::kW1) {
    finish_second<kG>(p, b, facc, slot_of);
  } else if constexpr (S::kTensorRotate) {
    finish_first_tensor<kG>(p, b, facc);
  } else {
    finish_first<kG>(p, b, facc);
  }
}

template <class S, int kOcc>
__global__ __launch_bounds__(S::kThreads, kOcc) void fitq_relu2_gemm_kernel(
    const GemmArgs p) {
  extern __shared__ __align__(16) unsigned char fitq_smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int item = static_cast<int>(blockIdx.x);

  Block<S> b;
  b.smem = detail::smem_address(fitq_smem);
  b.meta = b.smem + S::kMeta;
  const uint8_t* weights;
  const uint8_t* svh;
  const uint8_t* isign = nullptr;
  const int16_t* tok = nullptr;
  const int32_t* slot = nullptr;
  if constexpr (S::kW1) {
    const uint32_t id = p.items[item];
    if (id == kNoItem) return;
    const W1Tile* it = p.w1 + (id >> kItemShift);
    const int cb = static_cast<int>(id & kItemMask);
    b.first = it->first;
    b.rows = it->rows;
    b.unit = it->unit;
    b.col0 = cb * kColBlock;
    b.cols = min(kColBlock, it->inter - b.col0);
    b.chunks = p.hidden / kChunk;
    weights = p.pool + it->w_off + static_cast<int64_t>(cb) * 8 * b.chunks * S::kRun;
    svh = p.pool + it->svh_off + cb * kColBlock * 2;
    isign = p.pool + it->isign_off + cb * (kColBlock / 8);
    tok = it->tok;
  } else {
    const int per = p.hidden / kColBlock;
    const W2Tile* it = p.w2 + item / per;
    const int cb = item % per;
    b.first = it->first;
    b.rows = it->rows;
    b.unit = it->unit;
    b.col0 = cb * kColBlock;
    b.cols = kColBlock;
    b.chunks = it->inter / kChunk;
    weights = p.pool + it->w_off + static_cast<int64_t>(cb) * 8 * b.chunks * S::kRun;
    svh = p.pool + it->svh_off + cb * kColBlock * 2;
    slot = it->slot;
  }
  const int64_t src_row = row_stride(p.src_kmax);
  const int64_t src_meta = meta_stride(p.src_kmax);
  b.meta_row = static_cast<uint32_t>(2 * src_meta);
  const auto operand_row = [&](int r) -> int64_t {
    if constexpr (S::kW1) {
      if constexpr (S::kRows == 8) return tok[r];
      else return p.sorted[b.first + r] / p.top_k;
    } else {
      return b.first + r;
    }
  };

  if (b.rows == 0) return;

  // Scales, offsets, row scales and signs ride in the first copy group.
  {
    const int used = static_cast<int>(align16(b.chunks * 4) / 16);
    const int per_row = 2 * used;
    const int total = b.rows * per_row;
    for (int v = tid; v < total; v += S::kThreads) {
      const int r = v / per_row;
      const int k = v % per_row;
      const int64_t at = (k < used ? 0 : src_meta) + (k % used) * 16;
      detail::copy16_to(b.meta + r * b.meta_row + static_cast<uint32_t>(at),
                        p.src + operand_row(r) * src_row + p.src_kmax + at, 16);
    }
    if (tid < b.cols / 8)
      detail::copy16_to(b.smem + S::kSvh + tid * 16, svh + tid * 16, 16);
    if constexpr (S::kW1) {
      if (tid == S::kThreads - 1)
        detail::copy16_to(b.smem + S::kSign, isign, b.cols / 8);
    }
  }

  // Per-stage copy plan: 8 weight runs, then the live operand rows. Rows past
  // b.rows stay unset: their integer products are never read.
  const char* w_src[S::kWCopies];
  uint32_t w_dst[S::kWCopies];
  bool w_live[S::kWCopies];
#pragma unroll
  for (int j = 0; j < S::kWCopies; ++j) {
    const int v = tid + j * S::kThreads;
    const int run = v / (S::kRun / 16);
    w_live[j] = v < S::kWVecs && run * 16 < b.cols;
    w_src[j] = reinterpret_cast<const char*>(weights) +
               static_cast<int64_t>(run) * (b.chunks - 1) * S::kRun + v * 16;
    w_dst[j] = b.smem + S::kStageW + v * 16;
  }
  const char* x_src[S::kXCopies];
  uint32_t x_dst[S::kXCopies];
  bool x_live[S::kXCopies];
#pragma unroll
  for (int j = 0; j < S::kXCopies; ++j) {
    const int v = tid + j * S::kThreads;
    const int r = v >> 2;
    const int c = v & 3;
    x_live[j] = r < b.rows;
    x_src[j] = reinterpret_cast<const char*>(p.src) +
               operand_row(x_live[j] ? r : 0) * src_row + c * 16;
    x_dst[j] = b.smem + (r & (S::kRows - 1)) * 64 + ((c ^ ((r >> 1) & 3)) * 16);
  }
  uint32_t stage = 0;
  auto load = [&]() {
#pragma unroll
    for (int j = 0; j < S::kWCopies; ++j) {
      if ((j + 1) * S::kThreads <= S::kWVecs || w_live[j]) {
        if (b.cols == kColBlock || w_live[j])
          detail::copy16_to(w_dst[j] + stage, w_src[j], 16);
      }
      w_src[j] += S::kRun;
    }
#pragma unroll
    for (int j = 0; j < S::kXCopies; ++j) {
      if (x_live[j]) {
        detail::copy16_to(x_dst[j] + stage, x_src[j], 16);
        x_src[j] += kChunk;
      }
    }
    stage = (stage + S::kStage == S::kRing) ? 0u : (stage + S::kStage);
  };
#pragma unroll
  for (int s = 0; s < S::kStages - 1; ++s) {
    if (s < b.chunks) load();
    detail::copy_commit();
  }

  const auto slot_of = [&](int r) -> int {
    if constexpr (S::kRows == 8) return slot[r];
    else return p.sorted[b.first + r];
  };
  if constexpr (S::kGroups == 1) {
    run_tile<1, S>(p, b, load, slot_of);
  } else {
    switch ((b.rows + 7) >> 3) {
#define FITQ_RELU2_GROUPS(G)                                    \
  case G:                                                       \
    if constexpr (G <= S::kGroups) run_tile<G, S>(p, b, load, slot_of); \
    break;
      FITQ_RELU2_GROUPS(1) FITQ_RELU2_GROUPS(2) FITQ_RELU2_GROUPS(3)
      FITQ_RELU2_GROUPS(4) FITQ_RELU2_GROUPS(5) FITQ_RELU2_GROUPS(6)
      FITQ_RELU2_GROUPS(7) FITQ_RELU2_GROUPS(8)
#undef FITQ_RELU2_GROUPS
      default:
        break;
    }
  }
}

template <class S, int kOcc>
OnecatStatus launch_gemm(const GemmArgs& p, int64_t ctas, int dev,
                         cudaStream_t stream) {
  const int64_t smem = S::smem(p.src_kmax);
  if (smem > 48 * 1024) {
    static std::atomic<uint32_t> mask{0u};
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if (bit == 0u || (mask.load(std::memory_order_relaxed) & bit) == 0u) {
      ONECAT_CUDA_CHECK(cudaFuncSetAttribute(
          fitq_relu2_gemm_kernel<S, kOcc>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024));
      if (bit != 0u) mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  fitq_relu2_gemm_kernel<S, kOcc>
      <<<static_cast<unsigned int>(ctas), S::kThreads,
         static_cast<size_t>(smem), stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_moe_fitq_relu2_forward(gemm)");
}

// Defined per code group in moe_fitq_relu2_gemm_*.cu.
OnecatStatus dispatch_gemm(int32_t code, bool w1, bool decode, const GemmArgs& p,
                           int64_t ctas, int dev, cudaStream_t stream);

}  // namespace onecat::fitq::relu2
