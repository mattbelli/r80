// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ SM80 cp.async-pipelined u8 x s8 -> s32 IMMA GEMM.
// Adapted from vllm-ampere-next fitq_gemm.cuh (Apache-2.0), pure CUDA C ABI.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include "fitq_codec.cuh"
#include "fitq_common.cuh"

#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace onecat::fitq::detail {

// Decode launches. Blocks of 128 columns spread the 5 or 6 rows of one user evenly over the
// SMs, which blocks of 256 columns do not (59 us instead of 66 us at 27 experts).
struct DecodeShape {
  int warps, tiles_per_warp, stages, occupancy;
};
constexpr DecodeShape kDecodeGateUp{4, 2, 4, 4};
constexpr DecodeShape kDecodeDown{8, 2, 4, 2};
constexpr int kKC = 64;
constexpr int kSteps = kKC / 16;

template <int K, int N, int Projections, int StrideProjs, int TileRows, Code C,
          bool kBlock>
struct GemmShape {
  using Spec = CodeSpec<C>;
  static constexpr Code kCode = C;
  static constexpr bool kIsBlock = kBlock;
  static constexpr int kK = K;
  static constexpr int kN = N;
  static constexpr int kProjections = Projections;
  static constexpr int kStrideProjs = StrideProjs;
  static constexpr int kTileRows = TileRows;
  static constexpr bool kDecode = TileRows == 8;
  static constexpr DecodeShape kShape = StrideProjs == 2 ? kDecodeGateUp : kDecodeDown;
  static constexpr int kWarps = kDecode ? kShape.warps : 8;
  static constexpr int kThreads = 32 * kWarps;
  static constexpr int kTPW =
      (!kBlock && !(C == Code::kT5 && TileRows == 64) &&
       (N % (16 * kWarps * 2) == 0))
          ? (kDecode ? kShape.tiles_per_warp : 2)
          : 1;
  static constexpr int kStages = kBlock ? 3 : (kDecode ? kShape.stages : 4);
  static constexpr int kOccupancy = kDecode ? kShape.occupancy : 1;
  static constexpr int kTileBytes = Spec::kTileBytes;
  static constexpr int kBlockTiles = kWarps * kTPW;
  static constexpr int kChunks = K / kKC;
  static constexpr int kColBlocks = N / (16 * kBlockTiles);
  static constexpr int kTilesN = N / 16;
  static constexpr int64_t kOpRowBytes = op_row_bytes(K);
  static constexpr int64_t kPosOpBytes = int64_t(StrideProjs) * kOpRowBytes;
  static constexpr uint32_t kStageW = kTileRows * kKC;
  static constexpr uint32_t kStageBytes =
      kStageW + kSteps * kBlockTiles * kTileBytes;
  static constexpr int kSmemBytes = kStages * kStageBytes;

  static_assert(K % 128 == 0);
  static_assert(N % (16 * kBlockTiles) == 0);
  static_assert(kChunks >= kStages - 1);
  static_assert(kTileBytes % 16 == 0);
  static_assert(kStageBytes % 16 == 0);
  static_assert(Projections == 1 || Projections == 2);
  static_assert(StrideProjs == 1 || StrideProjs == 2);
  static_assert(TileRows == 8 || TileRows == 64);
};

__device__ __forceinline__ uint32_t smem_address(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void copy16_to(uint32_t dst, const void* src,
                                          int src_size) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst),
               "l"(src), "r"(src_size));
}

__device__ __forceinline__ void copy_commit() {
  asm volatile("cp.async.commit_group;");
}

template <int kPending>
__device__ __forceinline__ void copy_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending));
}

__device__ __forceinline__ void mma_u8s8(const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, int (&d)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix2_at(uint32_t address,
                                             uint32_t (&r)[2]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(address));
}

__device__ __forceinline__ void ldmatrix4_at(uint32_t address,
                                             uint32_t (&r)[4]) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(address));
}

template <class S>
__device__ __forceinline__ uint32_t next_stage(uint32_t offset) {
  return offset + S::kStageBytes == S::kStages * S::kStageBytes
             ? 0u
             : offset + S::kStageBytes;
}

template <class S>
__device__ __forceinline__ int64_t operand_row_offset(const GemmParams& p,
                                                      int64_t pos, int slot) {
  if constexpr (S::kStrideProjs == 2) {
    if (p.shared_op) {
      const int* sorted = p.table + RouteLayout::sorted_offset();
      return int64_t(sorted[pos] / served_top_k(S::kK)) * S::kOpRowBytes;
    }
  }
  return pos * S::kPosOpBytes + int64_t(slot) * S::kOpRowBytes;
}

template <int kG, class S, class Load>
__device__ __forceinline__ void run_tile_i8(const GemmParams& p, uint32_t smem,
                                            Load& load, int rows, int first,
                                            int expert, int proj, int slot,
                                            int cb) {
  constexpr int TPW = S::kTPW;
  constexpr bool kBlock = S::kIsBlock;
  constexpr float kCentre = S::Spec::kCentre;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;

  int acc[TPW][kG][4];
#pragma unroll
  for (int j = 0; j < TPW; ++j)
#pragma unroll
    for (int g = 0; g < kG; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[j][g][i] = 0;

  float facc[kBlock ? TPW : 1][kBlock ? kG : 1][kBlock ? 4 : 1];
  const float* meta[kBlock ? kG : 1][kBlock ? 2 : 1];
  if constexpr (kBlock) {
#pragma unroll
    for (int j = 0; j < TPW; ++j)
#pragma unroll
      for (int g = 0; g < kG; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.0f;
    const int t = lane & 3;
#pragma unroll
    for (int g = 0; g < kG; ++g)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int r = 8 * g + 2 * t + c;
        const int64_t pos = first + (r < rows ? r : 0);
        meta[g][c] = reinterpret_cast<const float*>(
            p.operand + operand_row_offset<S>(p, pos, slot) + S::kK);
      }
  }

  const uint32_t wbase = smem + S::kStageW + TPW * warp * S::kTileBytes;
  const TileDecoder<S::kCode> decoder(wbase, lane);

  const int lr = lane & 7;
  const int lv = (lane >> 3) & 1;
  const uint32_t b_row = smem + lr * 64;
  const int b_swz = (lr >> 1) & 3;

#pragma unroll
  for (int s = 0; s < S::kStages - 1; ++s) {
    load();
    copy_commit();
  }
  uint32_t read = 0;
  for (int chunk = 0; chunk < S::kChunks; ++chunk) {
    copy_wait<S::kStages - 2>();
    __syncthreads();
    if (chunk + S::kStages - 1 < S::kChunks) load();
    copy_commit();
#pragma unroll
    for (int s = 0; s < kSteps / 2; ++s) {
      uint32_t a[TPW][4];
#pragma unroll
      for (int j = 0; j < TPW; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t off =
              read + (2 * s + h) * (S::kBlockTiles * S::kTileBytes) +
              j * S::kTileBytes;
          decoder.decode(off, a[j][2 * h], a[j][2 * h + 1]);
        }
      }
      const uint32_t vec = static_cast<uint32_t>(((2 * s + lv) ^ b_swz) * 16);
      if constexpr (kG >= 2) {
#pragma unroll
        for (int g = 0; g + 1 < kG; g += 2) {
          uint32_t b[4];
          ldmatrix4_at(b_row + read + (g + (lane >> 4)) * 8 * 64 + vec, b);
#pragma unroll
          for (int j = 0; j < TPW; ++j) {
            mma_u8s8(a[j], b[0], b[1], acc[j][g]);
            mma_u8s8(a[j], b[2], b[3], acc[j][g + 1]);
          }
        }
        if constexpr (kG % 2 == 1) {
          uint32_t b[2];
          ldmatrix2_at(b_row + read + (kG - 1) * 8 * 64 + vec, b);
#pragma unroll
          for (int j = 0; j < TPW; ++j)
            mma_u8s8(a[j], b[0], b[1], acc[j][kG - 1]);
        }
      } else {
        uint32_t b[2];
        ldmatrix2_at(b_row + read + vec, b);
#pragma unroll
        for (int j = 0; j < TPW; ++j) mma_u8s8(a[j], b[0], b[1], acc[j][0]);
      }
    }
    if constexpr (kBlock) {
      if ((chunk & 1) == 1) {
        const int blk = chunk >> 1;
#pragma unroll
        for (int g = 0; g < kG; ++g) {
          float sc[2], off_c[2];
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            sc[c] = __ldg(meta[g][c] + blk);
            off_c[c] = kCentre * __ldg(meta[g][c] + S::kK / 128 + blk);
          }
#pragma unroll
          for (int j = 0; j < TPW; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              facc[j][g][i] =
                  fmaf(static_cast<float>(acc[j][g][i]) - off_c[i & 1],
                       sc[i & 1], facc[j][g][i]);
              acc[j][g][i] = 0;
            }
        }
      }
    }
    read = next_stage<S>(read);
  }

  const __half* svh_ptr = reinterpret_cast<const __half*>(
      p.pointers[int64_t(expert) * 9 + proj * 3 + 2]);
  const int col_base = (cb * S::kBlockTiles + TPW * warp) * 16 + (lane >> 2);
  float sr0[TPW], sr8[TPW];
#pragma unroll
  for (int j = 0; j < TPW; ++j) {
    const int col = col_base + j * 16;
    sr0[j] = fabsf(__half2float(__ldg(svh_ptr + col)));
    sr8[j] = fabsf(__half2float(__ldg(svh_ptr + col + 8)));
  }
  const int t = lane & 3;
#pragma unroll
  for (int g = 0; g < kG; ++g) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int r = 8 * g + 2 * t + c;
      if (r < rows) {
        const int64_t pos = first + r;
        float* out_row =
            p.out + (pos * S::kStrideProjs + slot) * S::kN + col_base;
        if constexpr (kBlock) {
#pragma unroll
          for (int j = 0; j < TPW; ++j) {
            out_row[j * 16] = facc[j][g][c] * __fmul_rn(p.unit, sr0[j]);
            out_row[j * 16 + 8] = facc[j][g][2 + c] * __fmul_rn(p.unit, sr8[j]);
          }
        } else {
          int64_t op_off;
          float u_scale;
          if constexpr (S::kStrideProjs == 2) {
            if (p.shared_op) {
              const int64_t tok =
                  int64_t(p.table[RouteLayout::sorted_offset() + pos] /
                          served_top_k(S::kK));
              op_off = tok * S::kOpRowBytes;
              u_scale = p.unscale[tok * 3];
            } else {
              op_off = pos * S::kPosOpBytes + int64_t(slot) * S::kOpRowBytes;
              u_scale = p.unscale[pos * 3 + proj];
            }
          } else {
            op_off = pos * S::kPosOpBytes;
            u_scale = p.unscale[pos * 3 + proj];
          }
          const float rsum =
              *reinterpret_cast<const float*>(p.operand + op_off + S::kK);
          const float offset = kCentre * rsum;
          const float scale = __fmul_rn(u_scale, p.unit);
#pragma unroll
          for (int j = 0; j < TPW; ++j) {
            out_row[j * 16] = (static_cast<float>(acc[j][g][c]) - offset) *
                              __fmul_rn(scale, sr0[j]);
            out_row[j * 16 + 8] =
                (static_cast<float>(acc[j][g][2 + c]) - offset) *
                __fmul_rn(scale, sr8[j]);
          }
        }
      }
    }
  }
}

// What a block multiplies: some rows of one expert with a part of the outputs of one projection.
struct GemmItem {
  int4 tile;  // expert, first position, rows
  int proj, slot, cb;
  int64_t trellis;
};

// S gives the shape; its code does not matter here.
template <class S>
__device__ __forceinline__ bool this_item(const GemmParams& p, GemmItem* it) {
  constexpr int kPerTile = S::kProjections * S::kColBlocks;
  const int64_t item = static_cast<int64_t>(blockIdx.x);
  if (item >= int64_t(p.table[1]) * kPerTile) return false;
  const int rest = static_cast<int>(item % kPerTile);
  it->cb = rest % S::kColBlocks;
  it->proj = p.first_proj + rest / S::kColBlocks;
  it->slot = (S::kStrideProjs == 1) ? 0 : it->proj;
  it->tile = reinterpret_cast<const int4*>(
      p.table + RouteLayout::tiles_offset(p.assignments))[item / kPerTile];
  it->trellis = p.pointers[int64_t(it->tile.x) * 9 + it->proj * 3];
  return true;
}

template <class S>
__global__ void __launch_bounds__(S::kThreads, S::kOccupancy)
    fitq_imma_gemm_kernel(GemmParams p) {
  GemmItem it;
  if (!this_item<S>(p, &it)) return;
  const auto* const trellis = static_cast<const unsigned char*>(untagged(it.trellis));
  extern __shared__ __align__(16) unsigned char gemm_shared[];
  const uint32_t smem = smem_address(gemm_shared);
  const int4 tile = it.tile;
  const int rows = tile.z, proj = it.proj, slot = it.slot, cb = it.cb;

  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kStepVectors = S::kBlockTiles * S::kTileBytes / 16;
  constexpr int kWVectors = kSteps * kStepVectors;
  constexpr int kOperandVectors = S::kTileRows * 4;
  constexpr int kStageVectors = kOperandVectors + kWVectors;
  constexpr int kCopies = (kStageVectors + S::kThreads - 1) / S::kThreads;
  const int padded_rows = (rows + 7) & ~7;
  constexpr int kWeightAdvance = kSteps * S::kTilesN * S::kTileBytes;

  const char* src[kCopies];
  uint32_t dst[kCopies];
  int size0;
  int advance0 = kKC;
  const auto init_weight_copy = [&](int j, int w_at) {
    src[j] = reinterpret_cast<const char*>(trellis) +
             (int64_t(w_at / kStepVectors) * S::kTilesN +
              int64_t(cb) * S::kBlockTiles) *
                 S::kTileBytes +
             (w_at % kStepVectors) * 16;
    dst[j] = smem + S::kStageW + w_at * 16;
  };
  static_assert(kOperandVectors <= S::kThreads);
  if constexpr (kOperandVectors == S::kThreads) {
    const int r = tid >> 2;
    const int c = tid & 3;
    const int64_t pos = int64_t(tile.y) + (r < rows ? r : 0);
    src[0] = reinterpret_cast<const char*>(
                 p.operand + operand_row_offset<S>(p, pos, slot)) +
             c * 16;
    dst[0] = smem + r * 64 + ((c ^ ((r >> 1) & 3)) * 16);
    size0 = r < padded_rows ? (r < rows ? 16 : 0) : -1;
  } else {
    const int at = tid < kStageVectors ? tid : kStageVectors - 1;
    if (at < kOperandVectors) {
      const int r = at >> 2;
      const int c = at & 3;
      const int64_t pos = int64_t(tile.y) + (r < rows ? r : 0);
      src[0] = reinterpret_cast<const char*>(
                   p.operand + operand_row_offset<S>(p, pos, slot)) +
               c * 16;
      dst[0] = smem + r * 64 + ((c ^ ((r >> 1) & 3)) * 16);
      size0 = tid < kOperandVectors && r < padded_rows ? (r < rows ? 16 : 0)
                                                       : -1;
      advance0 = kKC;
    } else {
      init_weight_copy(0, at - kOperandVectors);
      size0 = tid < kStageVectors ? 16 : -1;
      advance0 = kWeightAdvance;
    }
  }
#pragma unroll
  for (int j = 1; j < kCopies; ++j) {
    const int v = tid + j * S::kThreads;
    const int at = v < kStageVectors ? v : kStageVectors - 1;
    init_weight_copy(j, at - kOperandVectors);
  }

  uint32_t stage = 0;
  auto load = [&]() {
    if (size0 >= 0) {
      copy16_to(dst[0] + stage, src[0], size0);
      src[0] += (kOperandVectors == S::kThreads) ? kKC : advance0;
    }
#pragma unroll
    for (int j = 1; j < kCopies; ++j) {
      if ((j + 1) * S::kThreads <= kStageVectors ||
          tid + j * S::kThreads < kStageVectors) {
        copy16_to(dst[j] + stage, src[j], 16);
        src[j] += kWeightAdvance;
      }
    }
    stage = next_stage<S>(stage);
  };

  if constexpr (S::kTileRows == 8) {
    run_tile_i8<1, S>(p, smem, load, rows, tile.y, tile.x, proj, slot, cb);
  } else {
    switch ((rows + 7) >> 3) {
#define FITQ_GROUPS(G)                                                        \
  case G:                                                                     \
    run_tile_i8<G, S>(p, smem, load, rows, tile.y, tile.x, proj, slot, cb);   \
    break;
      FITQ_GROUPS(1) FITQ_GROUPS(2) FITQ_GROUPS(3) FITQ_GROUPS(4)
      FITQ_GROUPS(5) FITQ_GROUPS(6) FITQ_GROUPS(7) FITQ_GROUPS(8)
#undef FITQ_GROUPS
      default:
        break;
    }
  }
}

// Allows a kernel more than 48 KB of shared memory, once per device.
template <class S>
OnecatStatus allow_shared_memory(void (*kernel)(GemmParams), int dev) {
  if constexpr (S::kSmemBytes > 48 * 1024) {
    static std::atomic<uint32_t> smem_mask{0u};
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if (bit == 0u || (smem_mask.load(std::memory_order_relaxed) & bit) == 0u) {
      ONECAT_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             S::kSmemBytes));
      if (bit != 0u) smem_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  return ONECAT_OK;
}

template <class S>
OnecatStatus launch_items(void (*kernel)(GemmParams), const GemmParams& p, int64_t max_tiles,
                          cudaStream_t stream) {
  const int64_t max_items = max_tiles * S::kProjections * S::kColBlocks;
  if (max_items > std::numeric_limits<int>::max()) {
    onecat::detail::set_last_error("onecat_moe_fitq_forward: GEMM grid overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  kernel<<<static_cast<unsigned int>(max_items), S::kThreads, S::kSmemBytes, stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_moe_fitq_forward(gemm)");
}

template <Code C, int K, int N, int Projections, int StrideProjs, int TileRows,
          bool kBlock>
OnecatStatus launch_gemm(const GemmParams& p, int64_t max_tiles, int dev,
                         cudaStream_t stream) {
  using S = GemmShape<K, N, Projections, StrideProjs, TileRows, C, kBlock>;
  const OnecatStatus st = allow_shared_memory<S>(fitq_imma_gemm_kernel<S>, dev);
  return st != ONECAT_OK ? st
                         : launch_items<S>(fitq_imma_gemm_kernel<S>, p, max_tiles, stream);
}

template <Code C, int kHidden, int I>
inline OnecatStatus dispatch_gemm_width(int projs, int stride_projs,
                                        bool is_decode, bool is_block,
                                        const GemmParams& p, int64_t max_tiles,
                                        int dev, cudaStream_t stream) {
  if (is_decode) {
    if (is_block) {
      onecat::detail::set_last_error(
          "onecat_moe_fitq_forward: decode requires act_mode=0");
      return ONECAT_ERR_INVALID_ARG;
    }
    if (stride_projs == 2 && projs == 2) {
      return launch_gemm<C, kHidden, I, 2, 2, 8, false>(p, max_tiles, dev,
                                                        stream);
    }
    if (stride_projs == 2 && projs == 1) {
      return launch_gemm<C, kHidden, I, 1, 2, 8, false>(p, max_tiles, dev,
                                                        stream);
    }
    return launch_gemm<C, I, kHidden, 1, 1, 8, false>(p, max_tiles, dev,
                                                      stream);
  }
  if (is_block) {
    if (stride_projs == 2 && projs == 2) {
      return launch_gemm<C, kHidden, I, 2, 2, 64, true>(p, max_tiles, dev,
                                                        stream);
    }
    if (stride_projs == 2 && projs == 1) {
      return launch_gemm<C, kHidden, I, 1, 2, 64, true>(p, max_tiles, dev,
                                                        stream);
    }
    return launch_gemm<C, I, kHidden, 1, 1, 64, true>(p, max_tiles, dev,
                                                      stream);
  }
  if (stride_projs == 2 && projs == 2) {
    return launch_gemm<C, kHidden, I, 2, 2, 64, false>(p, max_tiles, dev,
                                                       stream);
  }
  if (stride_projs == 2 && projs == 1) {
    return launch_gemm<C, kHidden, I, 1, 2, 64, false>(p, max_tiles, dev,
                                                       stream);
  }
  return launch_gemm<C, I, kHidden, 1, 1, 64, false>(p, max_tiles, dev, stream);
}

template <Code C>
inline OnecatStatus dispatch_gemm_code(int hidden, int intermediate, int projs,
                                       int stride_projs, bool is_decode,
                                       bool is_block, const GemmParams& p,
                                       int64_t max_tiles, int dev,
                                       cudaStream_t stream) {
  return with_hidden(hidden, [&](auto h) {
    constexpr int kHidden = decltype(h)::value;
    if constexpr (kHidden != 5120 && CodeSpec<C>::kIsSplit) {
      onecat::detail::set_last_error(
          "onecat_moe_fitq_forward: no kernels for code %d at hidden_size %d",
          static_cast<int>(C), hidden);
      return ONECAT_ERR_UNSUPPORTED;
    } else {
      return with_intermediate(intermediate, [&](auto n) {
        return dispatch_gemm_width<C, kHidden, decltype(n)::value>(
            projs, stride_projs, is_decode, is_block, p, max_tiles, dev,
            stream);
      });
    }
  });
}

#define FITQ_DEFINE_GEMM_DISPATCH(C)                                           \
  template <>                                                                  \
  OnecatStatus dispatch_gemm<C>(int hidden, int intermediate, int projs,       \
                                int stride_projs, bool is_decode,              \
                                bool is_block, const GemmParams& p,            \
                                int64_t max_tiles, int dev,                    \
                                cudaStream_t stream) {                         \
    return dispatch_gemm_code<C>(hidden, intermediate, projs, stride_projs,    \
                                 is_decode, is_block, p, max_tiles, dev,       \
                                 stream);                                      \
  }

}  // namespace onecat::fitq::detail
