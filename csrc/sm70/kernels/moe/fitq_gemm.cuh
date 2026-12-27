// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ SM70 GEMM: trellis weights decoded in registers, u8 x s8 -> s32 with
// the four-way dot product (IDP.4A). Same integers as the SM80 kernels.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include "fitq_codec.cuh"
#include "fitq_common.cuh"

#include <cuda_fp16.h>

#include <cstdint>
#include <limits>

namespace onecat::fitq::detail {

// A warp owns 4 tiles of 16 output rows, a thread rows r and r + 8 of one of them. Each thread
// reads its own weights and the int8 input straight through the L1 cache: no shared memory, no
// barriers, and the weights of the next one or two input tiles are under way during the arithmetic.
constexpr int kWarps = 2;
constexpr int kTilesPerWarp = 4;

template <int K, int N, int Projections, int StrideProjs, int TileRows, Code C>
struct GemmShape {
  using Spec = CodeSpec<C>;
  static constexpr Code kCode = C;
  static constexpr int kK = K;
  static constexpr int kN = N;
  static constexpr int kProjections = Projections;
  static constexpr int kStrideProjs = StrideProjs;
  static constexpr int kTileRows = TileRows;
  static constexpr int kThreads = 32 * kWarps;
  // Blocks per SM the register count must leave room for.
  static constexpr int kOccupancy = TileRows == kDecodeTileRows ? 10 : 8;
  // Input tiles loaded ahead: small steps wait for memory, large ones for arithmetic.
  static constexpr int kAhead = TileRows == kDecodeTileRows ? 2 : 1;
  static constexpr int kBlockTiles = kWarps * kTilesPerWarp;
  static constexpr int kTilesN = N / 16;
  static constexpr int kColBlocks = kTilesN / kBlockTiles;
  static constexpr int kChunks = K / 16;
  static constexpr int kStride = kTilesN * Spec::kW;  // words from one input tile to the next
  static constexpr int64_t kOpRowBytes = op_row_bytes(K);
  static constexpr int64_t kPosOpBytes = int64_t(StrideProjs) * kOpRowBytes;

  static_assert(N % (16 * kBlockTiles) == 0);
  static_assert(kChunks % kAhead == 0);
  static_assert(TileRows == kDecodeTileRows || TileRows == kPrefillTileRows);
};

__device__ __forceinline__ int dot_u8s8(uint32_t a, uint32_t b, int c) {
  int d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Four weights from the 32 bits that end with a state, and the row's fine bits.
template <class Spec>
__device__ __forceinline__ uint32_t four_weights(uint32_t bits, int step, uint32_t fines) {
  if constexpr (Spec::kWord == Word::kSyAv) {
    return syav_word(bits, syav_k(step));
  } else {
    const uint32_t state = Spec::kL < 32 ? bits & 0x00FFFFFFu : bits;
    const uint32_t a = state * split_k0(step);
    uint32_t q = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    if constexpr (Spec::kWord == Word::kQ3) q += (state * split_k1(step)) & 0x0F0F0F0Fu;
    if constexpr (Spec::kF == 1) q += (fines << (3 - step)) & 0x08080808u;
    if constexpr (Spec::kF == 2) {
      q += (step == 0 ? fines << 2 : fines >> (2 * step - 2)) & 0x0C0C0C0Cu;
    }
    return q;
  }
}

// The 16 weights of an output row in a tile, four per result, in input order. Their four states lie
// in three words of the bit ring, the first one from bit `shift` on.
template <Code C>
__device__ __forceinline__ void decode_row(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t fines,
                                           int shift, uint32_t (&q)[4]) {
  using Spec = CodeSpec<C>;
  constexpr int kS = Spec::kS;
  static_assert(Spec::kL == 32 || (Spec::kL == 24 && Spec::kWord != Word::kSyAv));
  static_assert(Spec::kF * Spec::kDelta == 8 || Spec::kF == 0);
  const uint32_t a = __funnelshift_l(w1, w0, shift);
  const uint32_t b = __funnelshift_l(w2, w1, shift);
  const uint32_t c = w2 << shift;
  q[0] = four_weights<Spec>(a, 0, fines);
  q[1] = four_weights<Spec>(__funnelshift_l(b, a, kS), 1, fines);
  q[2] = four_weights<Spec>(__funnelshift_l(b, a, 2 * kS), 2, fines);
  if constexpr (3 * kS < 32) {
    q[3] = four_weights<Spec>(__funnelshift_l(b, a, 3 * kS), 3, fines);
  } else {
    q[3] = four_weights<Spec>(__funnelshift_l(c, b, 3 * kS - 32), 3, fines);
  }
}

// The 16 weights of output row r (0..7) in one tile are steps 4r..4r+3 of the trellis. Their
// states lie within three words of the bit ring, their fine bits in one word behind it, and row
// r + 8 has the same places half a ring on.
template <Code C>
struct RowDecoder {
  using Spec = CodeSpec<C>;
  static constexpr int kS = Spec::kS;
  static constexpr int kW = Spec::kWC;
  static constexpr int kHalf = kW / 2;
  static constexpr int kWords = Spec::kF == 0 ? 6 : 8;  // that a thread reads of a tile
  const uint32_t* first[2];
  const uint32_t* middle;  // the word after it is the third one of row r
  const uint32_t* last_of_upper;
  const uint32_t* fine;
  int shift, fine_shift;

  __device__ __forceinline__ RowDecoder(const uint32_t* tile, int r) {
    const int bit = (4 * r + 1) * kS - 32;
    const int at = bit < 0 ? bit + 64 * kS : bit;
    const int w = at >> 5;
    const int next = w + 1 < kW ? w + 1 : 0;
    shift = at & 31;
    first[0] = tile + w;
    first[1] = tile + (w + kHalf < kW ? w + kHalf : w - kHalf);
    middle = tile + next;
    last_of_upper = tile + (next + 1 + kHalf < kW ? next + 1 + kHalf : 0);
    if constexpr (Spec::kF == 1) {  // eight steps per word
      fine = tile + kW + (r >> 1);
      fine_shift = 4 * (r & 1);
    } else if constexpr (Spec::kF == 2) {  // four
      fine = tile + kW + r;
    }
  }

  __device__ __forceinline__ void load(int offset, uint32_t (&w)[kWords]) const {
    w[0] = __ldg(first[0] + offset);
    w[1] = __ldg(middle + offset);
    w[2] = __ldg(middle + 1 + offset);
    w[3] = __ldg(first[1] + offset);
    w[4] = __ldg(middle + kHalf + offset);
    w[5] = __ldg(last_of_upper + offset);
    if constexpr (Spec::kF != 0) {
      w[6] = __ldg(fine + offset);
      w[7] = __ldg(fine + 4 * Spec::kF + offset);
    }
  }

  __device__ __forceinline__ void advance(int words) {
    first[0] += words;
    first[1] += words;
    middle += words;
    last_of_upper += words;
    if constexpr (Spec::kF != 0) fine += words;
  }

  // The weights of row r (half 0) or r + 8, four per result, in input order.
  __device__ __forceinline__ void decode(const uint32_t (&all)[kWords], int half,
                                         uint32_t (&q)[4]) const {
    const uint32_t* const w = all + 3 * half;
    uint32_t fines = 0;
    if constexpr (Spec::kF != 0) fines = all[6 + half];
    if constexpr (Spec::kF == 1) fines >>= fine_shift;
    decode_row<C>(w[0], w[1], w[2], fines, shift, q);
  }
};

struct OperandRow {
  int64_t bytes;    // offset of the int8 row
  int64_t unscale;  // index of its scale
};

template <class S>
__device__ __forceinline__ OperandRow operand_row(const GemmParams& p, int64_t pos, int proj,
                                                  int slot) {
  if constexpr (S::kStrideProjs == 2) {
    if (p.shared_op) {  // one row per token for gate and up of all its experts
      const int64_t token =
          p.table[RouteLayout::sorted_offset() + pos] / served_top_k(S::kK);
      return {token * S::kOpRowBytes, token * 3};
    }
  }
  return {pos * S::kPosOpBytes + int64_t(slot) * S::kOpRowBytes, pos * 3 + proj};
}

// What a block multiplies: some rows of one expert with a part of the outputs of one projection.
struct GemmItem {
  int4 tile;  // expert, first position, rows
  int proj, slot, column_block;
  int64_t trellis;
};

// The item of a block. S gives the shape; its code does not matter here.
template <class S>
__device__ __forceinline__ void item_at(const GemmParams& p, int64_t block, GemmItem* it) {
  constexpr int kPerTile = S::kProjections * S::kColBlocks;
  const int rest = static_cast<int>(block % kPerTile);
  it->column_block = rest % S::kColBlocks;
  it->proj = p.first_proj + rest / S::kColBlocks;
  it->slot = S::kStrideProjs == 1 ? 0 : it->proj;
  it->tile = reinterpret_cast<const int4*>(
      p.table + RouteLayout::tiles_offset(p.assignments))[block / kPerTile];
  it->trellis = p.pointers[int64_t(it->tile.x) * 9 + it->proj * 3];
}

// The same, false if the block has none.
template <class S>
__device__ __forceinline__ bool item_of(const GemmParams& p, int64_t block, GemmItem* it) {
  if (block >= int64_t(p.table[1]) * (S::kProjections * S::kColBlocks)) return false;
  item_at<S>(p, block, it);
  return true;
}

// This block's item once more, and threadIdx.x, from numbers that are new to the compiler. Behind a
// long loop everything about them is then computed again instead of staying in registers.
template <class S>
__device__ __forceinline__ int item_again(GemmParams p, GemmItem* it) {
  uint32_t block, thread;
  asm volatile("mov.u32 %0, %%ctaid.x;\n\tmov.u32 %1, %%tid.x;" : "=r"(block), "=r"(thread));
  asm volatile("" : "+l"(p.assignments));
  item_at<S>(p, block, it);
  return static_cast<int>(thread);
}

// Adds the products of a thread's two output rows with kRows rows of inputs, kAhead input tiles at a
// time. The weights stand at the first of kChunks tiles, row g starts at in + x[g].
template <int kRows, int kAhead, int kChunks, int kStride, Code C>
__device__ __forceinline__ void add_products(RowDecoder<C>& weights, const unsigned char* in,
                                             const uint32_t (&x)[kRows], int (&acc)[2][kRows]) {
  static_assert(kChunks % kAhead == 0);
  constexpr int kWords = RowDecoder<C>::kWords;
  uint32_t ahead[kAhead][kWords];
#pragma unroll
  for (int u = 0; u < kAhead; ++u) weights.load(u * kStride, ahead[u]);
  for (int chunk = 0; chunk < kChunks; chunk += kAhead) {
    uint32_t now[kAhead][kWords];
#pragma unroll
    for (int u = 0; u < kAhead; ++u)
#pragma unroll
      for (int i = 0; i < kWords; ++i) now[u][i] = ahead[u][i];
    if (chunk + kAhead < kChunks) {
      weights.advance(kAhead * kStride);
#pragma unroll
      for (int u = 0; u < kAhead; ++u) weights.load(u * kStride, ahead[u]);
    }
#pragma unroll
    for (int u = 0; u < kAhead; ++u) {
      uint32_t low[4], high[4];
      weights.decode(now[u], 0, low);
      weights.decode(now[u], 1, high);
#pragma unroll
      for (int g = 0; g < kRows; ++g) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(in + x[g]) + u);
        const uint32_t b[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[0][g] = dot_u8s8(low[i], b[i], acc[0][g]);
          acc[1][g] = dot_u8s8(high[i], b[i], acc[1][g]);
        }
      }
    }
    in += kAhead * sizeof(uint4);
  }
}

template <int kRows, class S>
__device__ __forceinline__ void run_tile(const GemmParams& p, const GemmItem& it) {
  // Many rows need the registers for themselves.
  constexpr int kAhead = kRows > (S::Spec::kF == 0 ? 4 : 3) ? 1 : S::kAhead;
  const int tid = static_cast<int>(threadIdx.x);
  RowDecoder<S::kCode> weights(static_cast<const uint32_t*>(untagged(it.trellis)) +
                                   int64_t(it.column_block * S::kBlockTiles + (tid >> 3)) * S::Spec::kW,
                               tid & 7);

  uint32_t x[kRows];  // where the rows start
  int acc[2][kRows];
#pragma unroll
  for (int g = 0; g < kRows; ++g) {
    x[g] = static_cast<uint32_t>(
        operand_row<S>(p, int64_t(it.tile.y) + (g < it.tile.z ? g : 0), it.proj, it.slot).bytes);
    acc[0][g] = 0;
    acc[1][g] = 0;
  }
  add_products<kRows, kAhead, S::kChunks, S::kStride>(weights, p.operand, x, acc);

  GemmItem same;
  const int thread = item_again<S>(p, &same);
  const int4 tile = same.tile;
  const int proj = same.proj, slot = same.slot;
  const int output = (same.column_block * S::kBlockTiles + (thread >> 3)) * 16 + (thread & 7);
  const __half* const svh =
      reinterpret_cast<const __half*>(p.pointers[int64_t(tile.x) * 9 + proj * 3 + 2]) + output;
  const float size0 = fabsf(__half2float(__ldg(svh)));
  const float size8 = fabsf(__half2float(__ldg(svh + 8)));
#pragma unroll
  for (int g = 0; g < kRows; ++g) {
    if (g >= tile.z) continue;
    const int64_t pos = int64_t(tile.y) + g;
    const OperandRow row = operand_row<S>(p, pos, proj, slot);
    const float sum = *reinterpret_cast<const float*>(p.operand + row.bytes + S::kK);
    const float offset = S::Spec::kCentre * sum;
    const float scale = __fmul_rn(p.unscale[row.unscale], p.unit);
    float* const out = p.out + (pos * S::kStrideProjs + slot) * S::kN + output;
    out[0] = (static_cast<float>(acc[0][g]) - offset) * __fmul_rn(scale, size0);
    out[8] = (static_cast<float>(acc[1][g]) - offset) * __fmul_rn(scale, size8);
  }
}

template <class S>
__device__ __forceinline__ void run_item(const GemmParams& p, const GemmItem& it) {
  // Small steps have 1 to 3 rows per expert, large ones mostly full tiles.
  constexpr int kStep = S::kTileRows == kDecodeTileRows ? 1 : 4;
  switch ((it.tile.z + kStep - 1) / kStep) {
#define FITQ_ROWS(G)                                                                       \
  case G:                                                                                  \
    if constexpr (G * kStep <= S::kTileRows)                                               \
      run_tile<G * kStep, S>(p, it);                                                       \
    break;
    FITQ_ROWS(1) FITQ_ROWS(2) FITQ_ROWS(3) FITQ_ROWS(4)
    FITQ_ROWS(5) FITQ_ROWS(6) FITQ_ROWS(7) FITQ_ROWS(8)
#undef FITQ_ROWS
    default:
      break;
  }
}

template <class S>
__global__ void __launch_bounds__(S::kThreads, S::kOccupancy) fitq_dot_gemm_kernel(GemmParams p) {
  GemmItem it;
  if (item_of<S>(p, blockIdx.x, &it)) run_item<S>(p, it);
}

template <class S>
OnecatStatus launch_items(void (*kernel)(GemmParams), const GemmParams& p, int64_t max_tiles,
                          size_t shared_bytes, cudaStream_t stream) {
  const int64_t items = max_tiles * S::kProjections * S::kColBlocks;
  if (items > std::numeric_limits<int>::max()) {
    onecat::detail::set_last_error("onecat_moe_fitq_forward: GEMM grid overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  kernel<<<static_cast<unsigned int>(items), S::kThreads, shared_bytes, stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_moe_fitq_forward(gemm)");
}

template <class S>
OnecatStatus launch_gemm(const GemmParams& p, int64_t max_tiles, cudaStream_t stream) {
  return launch_items<S>(fitq_dot_gemm_kernel<S>, p, max_tiles, 0, stream);
}

template <Code C, int kTileRows>
OnecatStatus dispatch_gemm_rows(int hidden, int intermediate, int projs, int stride_projs,
                                const GemmParams& p, int64_t max_tiles, cudaStream_t stream) {
  return with_hidden(hidden, [&](auto h) {
    return with_intermediate(intermediate, [&](auto n) {
      constexpr int kH = decltype(h)::value;
      constexpr int kI = decltype(n)::value;
      if (stride_projs == 1) {
        return launch_gemm<GemmShape<kI, kH, 1, 1, kTileRows, C>>(p, max_tiles, stream);
      }
      return projs == 2
                 ? launch_gemm<GemmShape<kH, kI, 2, 2, kTileRows, C>>(p, max_tiles, stream)
                 : launch_gemm<GemmShape<kH, kI, 1, 2, kTileRows, C>>(p, max_tiles, stream);
    });
  });
}

#define FITQ_DEFINE_GEMM_DISPATCH(C)                                                         \
  template <>                                                                                \
  OnecatStatus dispatch_gemm<C>(int hidden, int intermediate, int projs, int stride_projs,   \
                                bool is_decode, bool is_block, const GemmParams& p,          \
                                int64_t max_tiles, int /*dev*/, cudaStream_t stream) {       \
    if (is_block) {                                                                          \
      onecat::detail::set_last_error("onecat_moe_fitq_forward: act_mode=1 requires SM80");   \
      return ONECAT_ERR_UNSUPPORTED;                                                         \
    }                                                                                        \
    return is_decode ? dispatch_gemm_rows<C, kDecodeTileRows>(                               \
                           hidden, intermediate, projs, stride_projs, p, max_tiles, stream)  \
                     : dispatch_gemm_rows<C, kPrefillTileRows>(                              \
                           hidden, intermediate, projs, stride_projs, p, max_tiles, stream); \
  }

}  // namespace onecat::fitq::detail
