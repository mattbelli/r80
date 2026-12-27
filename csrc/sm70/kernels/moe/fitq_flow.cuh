// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 2.0 SM70 small steps in one launch: gate and up, the activation, down. The
// blocks of gate and up come first. The last ones to finish for a tile (up to 6 rows of one expert)
// compute the inputs of down, a row each, and put the tile on a list. The blocks of down, which take the
// places of finished ones meanwhile, take the tiles in the order of that list. So the memory, which is
// the limit of a small step, never waits for the end of a launch. Blocks only ever wait for blocks of
// gate and up, and those that wait for others of their tile are fewer than its rows.
#pragma once

#include "fitq_gemm.cuh"
#include "fitq_staging.cuh"

#include <cstdint>
#include <type_traits>

namespace onecat::fitq::detail {

// Blocks like those of fitq_dot_gemm_kernel: 8 tiles wide, a thread takes rows r and r + 8 of one.
template <int K, int Parts, int N, bool Down, Code C>
struct FlowShape {
  using Spec = CodeSpec<C>;
  static constexpr Code kCode = C;
  static constexpr int kThreads = 32 * kWarps;
  static constexpr int kBlockTiles = kWarps * kTilesPerWarp;
  static constexpr int kTilesN = N / 16;
  static constexpr int kColBlocks = kTilesN / kBlockTiles;
  static constexpr int kChunks = K / 16 / Parts;
  static constexpr int kStride = kTilesN * Spec::kW;  // words from one input tile to the next
  static_assert(N % (16 * kBlockTiles) == 0 && K % (32 * Parts) == 0);
};

// A load of what another block of this launch wrote: never from the SM's own cache, which may hold an
// older state of the same line.
template <typename T>
__device__ __forceinline__ T fresh(const T* p) { return *const_cast<volatile const T*>(p); }

__device__ __forceinline__ FlowInputFit fresh(const FlowInputFit* p) {
  const auto w = static_cast<uint64_t>(fresh(reinterpret_cast<const int64_t*>(p)));
  return FlowInputFit{__uint_as_float(static_cast<uint32_t>(w)), __uint_as_float(static_cast<uint32_t>(w >> 32))};
}

// Two words of 8 bytes, each of which is whole.
__device__ __forceinline__ FlowOpened fresh(const FlowOpened* p) {
  FlowOpened t;
  asm volatile("ld.volatile.global.v2.s64 {%0, %1}, [%2];" : "=l"(t.trellis), "=l"(t.sizes) : "l"(p) : "memory");
  return t;
}

// Addresses of the expert's parts, and the inputs of gate and up as the blocks opening its rows need them.
struct TileFacts {
  int64_t parts[9];
  FlowInputFit in[kDecodeTileRows];
};

// The inputs of down for one row of a tile whose sums of gate and up are complete.
template <int kIntermediate, int kParts>
__device__ __forceinline__ void open_row(const FlowParams& f, const FlowTile& tile, int r, const TileFacts& facts,
                                         float* values) {
  constexpr int kBlocks = kIntermediate / 128;
  const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
  const auto part = [&](int i) { return reinterpret_cast<const __half*>(facts.parts[i]); };
  const __half *const gate_svh = part(2), *const up_svh = part(5), *const down_suh = part(7);
  const float gate_centre = centre_of(tagged_code(facts.parts[0]));
  const float up_centre = centre_of(tagged_code(facts.parts[3]));
  const int64_t pos = int64_t(tile.first) + r;
  const float gate_offset = gate_centre * facts.in[r].sum, up_offset = up_centre * facts.in[r].sum;
  const float scale = __fmul_rn(facts.in[r].scale, f.gate_up_unit);
  const int* const sums = f.sums + pos * 2 * kParts * kIntermediate;
  float peak = 0.0f;
#pragma unroll 1
  for (int b = warp; b < kBlocks; b += kWarps) {
    float v[4], g[4], u[4], gs[4], us[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = 128 * b + lane + 32 * i;
      int gate = 0, up = 0;
#pragma unroll
      for (int p = 0; p < kParts; ++p) {
        gate += fresh(sums + p * kIntermediate + col);
        up += fresh(sums + (kParts + p) * kIntermediate + col);
      }
      gs[i] = __half2float(__ldg(gate_svh + col));
      us[i] = __half2float(__ldg(up_svh + col));
      v[i] = __half2float(__ldg(down_suh + col));
      g[i] = (static_cast<float>(gate) - gate_offset) * __fmul_rn(scale, fabsf(gs[i]));
      u[i] = (static_cast<float>(up) - up_offset) * __fmul_rn(scale, fabsf(us[i]));
    }
    hadamard128_warp(g, lane);
    hadamard128_warp(u, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = swiglu_down_input(g[i], u[i], svh_out_sign_f(gs[i]), svh_out_sign_f(us[i]), v[i], f.swiglu_limit);
    hadamard128_warp(v, lane);
    peak = fmaxf(peak, lane_peak(v));
#pragma unroll
    for (int i = 0; i < 4; ++i) values[128 * b + lane + 32 * i] = v[i];
  }
  const float amax = fmaxf(block_peak<kWarps>(peak, lane, warp), 1e-8f);
  const float qs = 127.0f / amax;
  unsigned char* const row = f.down_in + pos * flow_row_bytes(kIntermediate);
  int sum = 0;
#pragma unroll 1
  for (int b = warp; b < kBlocks; b += kWarps) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = i8_quant(values[128 * b + lane + 32 * i], qs);
      sum += q;
      row[128 * b + lane + 32 * i] = uint8_t(int8_t(q));
    }
  }
  sum = block_isum<kWarps>(sum, lane, warp);
  if (threadIdx.x == 0)
    *reinterpret_cast<FlowInputFit*>(row + kIntermediate) = FlowInputFit{static_cast<float>(sum), amax / 127.0f};
}

template <int kIntermediate, int kParts>
struct Flow {
  static constexpr int kHidden = 6144;
  template <Code C>
  using GateUp = FlowShape<kHidden, kParts, kIntermediate, false, C>;
  template <Code C>
  using Down = FlowShape<kIntermediate, 1, kHidden, true, C>;
  static constexpr int kThreads = Down<Code::kFq2>::kThreads;
  static constexpr int kColBlocks = GateUp<Code::kFq2>::kColBlocks;
  static constexpr int kGateUpBlocks = 2 * kColBlocks * kParts;  // of a tile
  static constexpr int kDownBlocks = Down<Code::kFq2>::kColBlocks;
  static constexpr int kSmemBytes = kIntermediate * int(sizeof(float));
};

// Calls work(code, rows) with both as constants.
template <class Work>
__device__ __forceinline__ void with_code_and_rows(int64_t trellis, int rows, Work&& work) {
  const auto with_rows = [&](auto code) {
    switch (rows) {
#define FITQ_ROWS(G)                                           \
  case G:                                                      \
    work(code, std::integral_constant<int, G>{});              \
    break;
      FITQ_ROWS(1) FITQ_ROWS(2) FITQ_ROWS(3) FITQ_ROWS(4) FITQ_ROWS(5) FITQ_ROWS(6)
#undef FITQ_ROWS
      default:
        break;
    }
  };
  static_assert(kDecodeTileRows == 6);
  switch (tagged_code(trellis)) {
#define FITQ_CODE(C)                                 \
  case C:                                            \
    with_rows(std::integral_constant<Code, C>{});    \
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

// The sums of a thread's two output rows over one part of the inputs. `row_at(g)`: input row g.
template <class S, int kRows, class RowAt>
__device__ __forceinline__ void flow_sums(int64_t trellis, int column_block, int part, const unsigned char* in,
                                          RowAt&& row_at, int (&acc)[2][kRows]) {
  // Many rows need the registers for themselves.
  constexpr int kAhead = kRows > (S::Spec::kF == 0 ? 4 : 3) ? 1 : 2;
  const int tid = static_cast<int>(threadIdx.x), from = part * S::kChunks;
  RowDecoder<S::kCode> weights(static_cast<const uint32_t*>(untagged(trellis)) + int64_t(from) * S::kStride +
                                   int64_t(column_block * S::kBlockTiles + (tid >> 3)) * S::Spec::kW,
                               tid & 7);
  uint32_t x[kRows];
#pragma unroll
  for (int g = 0; g < kRows; ++g) {
    x[g] = static_cast<uint32_t>(row_at(g) - in);
    acc[0][g] = 0;
    acc[1][g] = 0;
  }
  add_products<kRows, kAhead, S::kChunks, S::kStride>(weights, in + from * 16, x, acc);
}

// Outputs of down: block `item % kDownBlocks` of the tile that opened as number item / kDownBlocks.
template <int kIntermediate, int kParts>
__device__ __forceinline__ void flow_down(const FlowParams& f, int64_t item) {
  using F = Flow<kIntermediate, kParts>;
  __shared__ FlowOpened tile;
  const int tid = static_cast<int>(threadIdx.x);
  // Many blocks wait for the same few places, so one thread of each looks, and not all the time.
  if (tid == 0) {
    FlowOpened t;
    for (t = fresh(f.opened + item / F::kDownBlocks); t.trellis == 0 || t.sizes == 0;
         t = fresh(f.opened + item / F::kDownBlocks))
      asm volatile("nanosleep.u32 64;");
    tile = t;
  }
  __syncthreads();
  const int64_t trellis = tile.trellis;
  const int first = tile.first(), column_block = static_cast<int>(item % F::kDownBlocks);
  const int output = (column_block * 8 + (tid >> 3)) * 16 + (tid & 7);
  with_code_and_rows(trellis, tile.rows(), [&](auto code, auto rows) {
    using S = typename F::template Down<decltype(code)::value>;
    constexpr int kRows = decltype(rows)::value;
    int acc[2][kRows];
    const auto row_at = [&](int g) { return f.down_in + (int64_t(first) + g) * flow_row_bytes(kIntermediate); };
    flow_sums<S, kRows>(trellis, column_block, 0, f.down_in, row_at, acc);
    const __half* const sizes = tile.sizes_at() + output;
    const float size0 = fabsf(__half2float(__ldg(sizes))), size8 = fabsf(__half2float(__ldg(sizes + 8)));
#pragma unroll
    for (int g = 0; g < kRows; ++g) {
      const FlowInputFit in = fresh(reinterpret_cast<const FlowInputFit*>(row_at(g) + kIntermediate));
      const float offset = S::Spec::kCentre * in.sum, scale = __fmul_rn(in.scale, f.down_unit);
      float* const out = f.out + (int64_t(first) + g) * F::kHidden + output;
      out[0] = (static_cast<float>(acc[0][g]) - offset) * __fmul_rn(scale, size0);
      out[8] = (static_cast<float>(acc[1][g]) - offset) * __fmul_rn(scale, size8);
    }
  });
}

// Sums of gate or up of one tile over a part of the inputs. The last blocks of a tile open it.
template <int kIntermediate, int kParts>
__device__ __forceinline__ void flow_gate_up(const FlowParams& f, const FlowTile& tile, int64_t item,
                                             float* values) {
  using F = Flow<kIntermediate, kParts>;
  const int tid = static_cast<int>(threadIdx.x);
  int rest = static_cast<int>(item % F::kGateUpBlocks);
  const int part = rest / (2 * F::kColBlocks);
  rest %= 2 * F::kColBlocks;
  const int up = rest / F::kColBlocks, column_block = rest % F::kColBlocks;
  const auto row_at = [&](int g) { return f.in + int64_t(tile.tokens >> (8 * g) & 255) * op_row_bytes(F::kHidden); };
  with_code_and_rows(up ? tile.up : tile.gate, tile.rows, [&](auto code, auto rows) {
    using S = typename F::template GateUp<decltype(code)::value>;
    constexpr int kRows = decltype(rows)::value;
    int acc[2][kRows];
    flow_sums<S, kRows>(up ? tile.up : tile.gate, column_block, part, f.in, row_at, acc);
    const int output = (column_block * 8 + (tid >> 3)) * 16 + (tid & 7);
#pragma unroll
    for (int g = 0; g < kRows; ++g) {
      int* const out = f.sums + (((int64_t(tile.first) + g) * 2 + up) * kParts + part) * kIntermediate + output;
      out[0] = acc[0][g];
      out[8] = acc[1][g];
    }
  });

  // The last blocks of a tile to come here open one row each, once all are done. What they need for that
  // comes along with the count.
  __shared__ int finished;
  __shared__ TileFacts facts;
  int* const done = &f.tiles[item / F::kGateUpBlocks].done;
  __threadfence();
  __syncthreads();
  if (tid < 9) facts.parts[tid] = f.pointers[int64_t(tile.expert) * 9 + tid];
  if (tid < tile.rows) facts.in[tid] = *reinterpret_cast<const FlowInputFit*>(row_at(tid) + F::kHidden);
  if (tid == F::kThreads - 1) finished = atomicAdd(done, 1) + 1;
  __syncthreads();
  const int r = F::kGateUpBlocks - finished;
  if (r >= tile.rows) return;
  int place = 0;
  if (tid == 0) {
    if (r == 0) {
      place = atomicAdd(f.header + 1, 1);
    } else {
      while (fresh(done) < F::kGateUpBlocks) asm volatile("nanosleep.u32 64;");
    }
  }
  __syncthreads();
  __threadfence();
  open_row<kIntermediate, kParts>(f, tile, r, facts, values);
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    // The place of the tile on the list, from the block that came last, and the rows that are open.
    const uint32_t mine = (static_cast<uint32_t>(place) << 8) + 1u;
    const uint32_t all = atomicAdd(&f.tiles[item / F::kGateUpBlocks].open, mine) + mine;
    if (static_cast<int>(all & 255u) == tile.rows) {
      const auto put = [](int64_t* at, int64_t word) {
        atomicExch(reinterpret_cast<unsigned long long*>(at), static_cast<unsigned long long>(word));
      };
      place = static_cast<int>(all >> 8);
      put(&f.opened[place].trellis, facts.parts[6]);
      put(&f.opened[place].sizes, FlowOpened::pack(facts.parts[8], tile.first, tile.rows));
    }
  }
}

template <int kIntermediate, int kParts>
__global__ void __launch_bounds__(Flow<kIntermediate, kParts>::kThreads, 10) fitq_flow_kernel(FlowParams f) {
  using F = Flow<kIntermediate, kParts>;
  extern __shared__ float flow_values[];
  const int64_t block = blockIdx.x;
  // Both loads at once, though blocks of down have no use for the second.
  const FlowTile tile = f.tiles[min(block / F::kGateUpBlocks, int64_t(f.max_tiles) - 1)];
  const int64_t tiles = f.header[0], gate_up_blocks = tiles * F::kGateUpBlocks;
  if (block < gate_up_blocks) {
    flow_gate_up<kIntermediate, kParts>(f, tile, block, flow_values);
  } else if (block < gate_up_blocks + tiles * F::kDownBlocks) {
    flow_down<kIntermediate, kParts>(f, block - gate_up_blocks);
  }
}

}  // namespace onecat::fitq::detail
