// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 2.0 SM80 small steps in one launch: gate and up, the activation, down. The
// blocks of gate and up come first. The last ones to finish for a tile (up to 8 rows of one expert)
// compute the inputs of down, a row each, and put the tile on a list. The blocks of down, which take the
// places of finished ones meanwhile, take the tiles in the order of that list. So the memory, which is
// the limit of a small step, never waits for the end of a launch. Blocks only ever wait for blocks of
// gate and up, and those that wait for others of their tile are fewer than its rows.
//
// While the memory is busy, a load takes some microseconds. So a block learns what it has to do with
// as few loads after each other as possible. What it needs only for its results it loads after the
// products: before them, such loads delay the first product by as much.
#pragma once

#include "../common/sm80_cache_hints.cuh"
#include "fitq_gemm.cuh"
#include "fitq_staging.cuh"

#include <cstdint>
#include <type_traits>

namespace onecat::fitq::detail {

// Up to so many rows of a tile take the weights as sums of 4-bit fields of hashed words, which
// `mma.m16n8k64` adds up itself: no masks, shifts and sums before the product. A row of ones behind
// them gives the sums of the weights. More rows take the weights in bytes.
constexpr int kFlowNibbleRows = 3;

// A block multiplies 64 inputs per stage: weights 4 tiles deep and 8 wide. A warp has two tiles next
// to each other, and a lane rows r and r + 8 of one of the four tiles behind each: the 16 weights of
// a row come from four states, which lie in two or three words. For this the inputs lie in the order
// of flow_place.
template <int K, int Parts, int N, bool Down, Code C>
struct FlowShape {
  using Spec = CodeSpec<C>;
  static_assert(Spec::kIsSplit && Spec::kSc == 1u && Spec::kF <= 2);
  static constexpr Code kCode = C;
  static constexpr bool kDown = Down;
  static constexpr int kWarps = 4;
  static constexpr int kThreads = 32 * kWarps;
  static constexpr int kTiles = 2;  // of a warp
  static constexpr int kBlockTiles = kWarps * kTiles;
  static constexpr int kStages = 4;
  static constexpr int kTileBytes = Spec::kTileBytes;
  static constexpr int kTilesN = N / 16;
  static constexpr int kColBlocks = kTilesN / kBlockTiles;
  static constexpr int kChunks = K / kKC / Parts;
  // The four tiles behind each other are shifted by 32 bytes, so that no two lanes meet in a bank.
  static constexpr uint32_t kStepBytes = kBlockTiles * kTileBytes + 32;
  static constexpr uint32_t kStageW = kDecodeTileRows * kKC;
  static constexpr uint32_t kStageBytes = kStageW + kSteps * kStepBytes;
  static constexpr int kSmemBytes = kStages * kStageBytes;
  // Words with fields only in the low half of each byte: the third field of a coarse value, and the
  // fine bits.
  static constexpr int kLow = (Spec::kIsQ2 ? 0 : 1) + (Spec::kF > 0 ? 1 : 0);
  static_assert(K % (kKC * Parts) == 0 && N % (16 * kBlockTiles) == 0);
};

__device__ __forceinline__ void mma_u4u4(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int (&d)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The states of two rows of a tile, r and r + 8, which lie half a ring apart.
template <Code C>
class RowStates {
 public:
  using Spec = CodeSpec<C>;
  static constexpr int kBits = Spec::kSC, kL = Spec::kL, kWords = Spec::kWC;
  static_assert((kBits == 8 && kL == 32) || (kBits == 10 && kL == 32) || (kBits == 6 && kL == 24));

  __device__ __forceinline__ RowStates(uint32_t tile, int r) {
    const int bit_raw = (4 * r + 1) * kBits - kL;
    const int bit = bit_raw < 0 ? bit_raw + 64 * kBits : bit_raw;
    const int w = bit >> 5;
    first_ = tile + 4u * w;
    next_ = tile + 4u * (w + 1 < kWords ? w + 1 : 0);
    shift_ = bit & 31;
    if constexpr (Spec::kF == 1) {
      fine_ = tile + 4u * (kWords + (r >> 1));
      turn_ = (3 - 4 * (r & 1)) & 31;
    } else if constexpr (Spec::kF == 2) {
      fine_ = tile + 4u * (kWords + r);
    }
  }

  // The four states of row r (half 0) or r + 8 of the tile `off` bytes behind the first one.
  __device__ __forceinline__ void read(uint32_t off, int half, uint32_t (&x)[4]) const {
    constexpr uint32_t kHalf = 2u * kWords;  // in bytes
    const uint32_t w0 = half == 0 ? lds32(first_ + off) : lds32(next_ + off + kHalf - 4);
    const uint32_t w1 = lds32(next_ + off + half * kHalf);
    if constexpr (kBits == 8) {
      x[0] = __funnelshift_l(w1, w0, 8);
      x[1] = __funnelshift_l(w1, w0, 16);
      x[2] = __funnelshift_l(w1, w0, 24);
      x[3] = w1;
    } else {
      const uint32_t w2 = lds32(next_ + off + half * kHalf + 4);
      const uint32_t a = __funnelshift_l(w1, w0, shift_), b = __funnelshift_l(w2, w1, shift_);
      if constexpr (kBits == 10) {
        x[0] = a;
        x[1] = __funnelshift_l(b, a, 10);
        x[2] = __funnelshift_l(b, a, 20);
        x[3] = __funnelshift_l(b, a, 30);
      } else {
        x[0] = a >> 8;
        x[1] = a << 6 >> 8;
        x[2] = __funnelshift_l(b, a, 12) >> 8;
        x[3] = __funnelshift_l(b, a, 18) >> 8;
      }
    }
  }

  // Their fine bits, and those of step 0 to 3 as eights, or eights and fours, of the low half bytes.
  __device__ __forceinline__ uint32_t read_fine(uint32_t off, int half) const {
    const uint32_t f = lds32(fine_ + off + half * 16u * Spec::kF);
    return Spec::kF == 1 ? __funnelshift_l(f, f, turn_) : f;
  }
  static __device__ __forceinline__ uint32_t fine(uint32_t f, int step) {
    if constexpr (Spec::kF == 1) return (f >> step) & 0x08080808u;
    return (step == 0 ? f << 2 : f >> (2 * step - 2)) & 0x0C0C0C0Cu;
  }

 private:
  uint32_t first_, next_, fine_ = 0;
  int shift_, turn_ = 0;
};

// What a block multiplies: a part of the inputs of some rows with 128 outputs.
struct FlowItem {
  int64_t trellis;  // with its code
  int rows, column_block, part, missing;
};

// Leaves the sums of products in acc[tile]. in_row: the input row whose bytes a lane copies.
template <class S>
__device__ __forceinline__ void run_flow_item(const FlowItem& it, const unsigned char* in_row, uint32_t smem,
                                              int (&acc)[S::kTiles][4]) {
  using Spec = typename S::Spec;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const bool few = it.rows <= kFlowNibbleRows;
  // A narrower expert has fewer inputs of down, or fewer outputs of gate and up.
  const int chunks = S::kChunks - (S::kDown ? 128 / kKC * it.missing : 0);
  const int tiles_n = S::kTilesN - (S::kDown ? 0 : 128 / 16 * it.missing);
  const int advance = kSteps * tiles_n * S::kTileBytes, from = it.part * S::kChunks;

  constexpr int kStepUnits = S::kBlockTiles * S::kTileBytes / 16;
  constexpr int kUnits = kSteps * kStepUnits;
  constexpr int kCopies = (kUnits + S::kThreads - 1) / S::kThreads;
  const int row = tid >> 2, unit = tid & 3;
  const bool has_row = row < it.rows;
  const char* row_src = reinterpret_cast<const char*>(in_row) + from * kKC + unit * 16;
  // Every pair of rows lies turned by another 16 bytes, so that a matrix load meets no bank twice.
  const uint32_t row_dst = smem + row * kKC + (unit ^ ((row >> 1) & 3)) * 16;
  const auto* const trellis = static_cast<const char*>(untagged(it.trellis)) + int64_t(from) * advance +
                              int64_t(it.column_block) * S::kBlockTiles * S::kTileBytes;
  const char* src[kCopies];
#pragma unroll
  for (int j = 0; j < kCopies; ++j) {
    const int v = tid + j * S::kThreads, at = v < kUnits ? v : 0;
    src[j] = trellis + int64_t(at / kStepUnits) * tiles_n * S::kTileBytes + (at % kStepUnits) * 16;
  }
  uint32_t stage = 0;
  const auto load = [&]() {
    if (has_row) {
      copy16_to(row_dst + stage, row_src, 16);
      row_src += kKC;
    }
#pragma unroll
    for (int j = 0; j < kCopies; ++j) {
      const int v = tid + j * S::kThreads;
      if ((j + 1) * S::kThreads <= kUnits || v < kUnits) {
        sm80::copy16_once(smem + S::kStageW + v * 16 + v / kStepUnits * 32 + stage, src[j]);
        src[j] += advance;
      }
    }
    stage = next_stage<S>(stage);
  };
#pragma unroll
  for (int s = 0; s < S::kStages - 1; ++s) {
    load();
    copy_commit();
  }
  if (few) {
    for (int i = tid; i < S::kStages * kKC / 4; i += S::kThreads) {
      const uint32_t to = smem + i / (kKC / 4) * S::kStageBytes + kFlowNibbleRows * kKC + i % (kKC / 4) * 4;
      asm volatile("st.shared.u32 [%0], %1;" ::"r"(to), "r"(0x01010101u) : "memory");
    }
  }

#pragma unroll
  for (int j = 0; j < S::kTiles; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0;

  const RowStates<S::kCode> states(
      smem + S::kStageW + (lane & 3) * S::kStepBytes + S::kTiles * warp * S::kTileBytes, lane >> 2);
  // Few rows: columns 2r and 2r + 1 of a product take the low and the high half of row r. Inputs
  // count from -128, which makes the high half a number from 0 to 15.
  const int col = lane & 7, input_row = few ? col >> 1 : col;
  const uint32_t in_at = smem + input_row * kKC;
  const int in_turn = (input_row >> 1) & 3, in_half = (lane >> 3) & 1;
  const int high = ((lane >> 2) & 1) * 4;
  const uint32_t flip = high ? 0x08080808u : 0u;
  uint32_t read = 0;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    copy_wait<S::kStages - 2>();
    __syncthreads();
    if (chunk + S::kStages - 1 < chunks) load();
    copy_commit();
    uint32_t in[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s) ldmatrix2_at(in_at + read + ((2 * s + in_half) ^ in_turn) * 16, in[s]);
#pragma unroll
    for (int j = 0; j < S::kTiles; ++j) {
      uint32_t x[2][4], f[2];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        states.read(read + j * S::kTileBytes, half, x[half]);
        if constexpr (Spec::kF > 0) f[half] = states.read_fine(read + j * S::kTileBytes, half);
      }
      if (few) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          uint32_t both[4], low[2][4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int step = 2 * s + (i >> 1), half = i & 1;
            both[i] = x[half][step] * split_k0(step);
            if constexpr (!Spec::kIsQ2) low[0][i] = x[half][step] * split_k1(step);
            if constexpr (Spec::kF > 0) low[Spec::kIsQ2 ? 0 : 1][i] = states.fine(f[half], step);
          }
          const uint32_t b0 = ((in[s][0] >> high) & 0x0F0F0F0Fu) ^ flip;
          const uint32_t b1 = ((in[s][1] >> high) & 0x0F0F0F0Fu) ^ flip;
          mma_u4u4(both, b0 * 17u, b1 * 17u, acc[j]);  // words with fields in both halves
#pragma unroll
          for (int l = 0; l < S::kLow; ++l) mma_u4u4(low[l], b0, b1, acc[j]);
        }
      } else {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          uint32_t q[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int step = 2 * s + (i >> 1), half = i & 1;
            q[i] = Spec::kIsQ2 ? coarse_q2(x[half][step], split_k0(step))
                               : coarse_q3(x[half][step], split_k0(step), split_k1(step));
            if constexpr (Spec::kF > 0) q[i] += states.fine(f[half], step);
          }
          mma_u8s8(q, in[s][0], in[s][1], acc[j]);
        }
      }
    }
    read = next_stage<S>(read);
  }
}

// Gives the sums of a block to put(input row, sum[tile][half]): of output rows lane / 4 and that + 8.
template <class S, class Put>
__device__ __forceinline__ void each_row(const int (&acc)[S::kTiles][4], int rows, Put&& put) {
  const int c = static_cast<int>(threadIdx.x) & 3;
  int sum[S::kTiles][2];
  if (rows <= kFlowNibbleRows) {
#pragma unroll
    for (int j = 0; j < S::kTiles; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int ones = __shfl_sync(0xffffffffu, acc[j][2 * h], kFlowNibbleRows, 4);
        sum[j][h] = acc[j][2 * h] + 16 * acc[j][2 * h + 1] - 128 * ones;
      }
    if (c < rows) put(c, sum);
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (2 * c + i >= rows) continue;
#pragma unroll
      for (int j = 0; j < S::kTiles; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) sum[j][h] = acc[j][2 * h + i];
      put(2 * c + i, sum);
    }
  }
}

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

__device__ __forceinline__ float centre_of(Code code) { return 0.5f * static_cast<float>(weight_span(code)); }

// Addresses of the expert's parts, and the inputs of gate and up as the blocks opening its rows need them.
struct TileFacts {
  int64_t parts[9];
  FlowInputFit in[kDecodeTileRows];
};

// The inputs of down for one row of a tile whose sums of gate and up are complete.
template <int kIntermediate, int kParts>
__device__ __forceinline__ void open_row(const FlowParams& f, const FlowTile& tile, int r, const TileFacts& facts,
                                         int missing, float* values) {
  constexpr int kWarps = 4;
  const int blocks = kIntermediate / 128 - missing;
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
  for (int b = warp; b < blocks; b += kWarps) {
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
  unsigned char* const row = f.down_in + pos * op_row_bytes(kIntermediate);
  int sum = 0;
#pragma unroll 1
  for (int b = warp; b < blocks; b += kWarps) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = i8_quant(values[128 * b + lane + 32 * i], qs);
      sum += q;
      row[flow_place(128 * b + lane + 32 * i)] = uint8_t(int8_t(q));
    }
  }
  sum = block_isum<kWarps>(sum, lane, warp);
  if (threadIdx.x == 0)
    *reinterpret_cast<FlowInputFit*>(row + kIntermediate) = FlowInputFit{static_cast<float>(sum), amax / 127.0f};
}

template <int kHidden, int kIntermediate, int kParts>
struct Flow {
  static constexpr int kHiddenDim = kHidden;
  template <Code C>
  using GateUp = FlowShape<kHidden, kParts, kIntermediate, false, C>;
  template <Code C>
  using Down = FlowShape<kIntermediate, 1, kHidden, true, C>;
  using AnyGateUp = GateUp<Code::kT4>;  // the code with the largest tiles
  using AnyDown = Down<Code::kT4>;
  static constexpr int kThreads = AnyDown::kThreads;
  static constexpr int kColBlocks = AnyGateUp::kColBlocks;
  static constexpr int kGateUpBlocks = 2 * kColBlocks * kParts;  // of a tile
  static constexpr int kDownBlocks = AnyDown::kColBlocks;
  static constexpr int kSmemBytes = AnyDown::kSmemBytes;
  static_assert(kIntermediate / kColBlocks == 128 && AnyGateUp::kSmemBytes == kSmemBytes);
  static_assert(kSmemBytes >= kIntermediate * int(sizeof(float)));
};

template <class Work>
__device__ __forceinline__ void with_code(int64_t trellis, Work&& work) {
  switch (tagged_code(trellis)) {
#define FITQ_CODE(C)                               \
  case C:                                          \
    work(std::integral_constant<Code, C>{});       \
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

// Outputs of down: block `item % kDownBlocks` of the tile that opened as number item / kDownBlocks.
template <int kHidden, int kIntermediate, int kParts>
__device__ __forceinline__ void flow_down(const FlowParams& f, int64_t item, uint32_t smem) {
  using F = Flow<kHidden, kIntermediate, kParts>;
  __shared__ FlowOpened tile;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, row = tid >> 2;
  // Many blocks wait for the same few places, so one thread of each looks, and not all the time.
  if (tid == 0) {
    FlowOpened t;
    for (t = fresh(f.opened + item / F::kDownBlocks); t.trellis == 0 || t.sizes == 0;
         t = fresh(f.opened + item / F::kDownBlocks))
      asm volatile("nanosleep.u32 64;");
    tile = t;
  }
  __syncthreads();
  const __half* const sizes = tile.sizes_at();
  const int64_t first = tile.first();
  const FlowItem it{tile.trellis, tile.rows(), static_cast<int>(item % F::kDownBlocks), 0, missing_blocks(tile.trellis)};
  const auto row_at = [&](int r) { return f.down_in + (first + r) * op_row_bytes(kIntermediate); };
  const int out_col = (it.column_block * 8 + 2 * (tid >> 5)) * 16 + (lane >> 2);
  with_code(it.trellis, [&](auto code) {
    using S = typename F::template Down<decltype(code)::value>;
    int acc[S::kTiles][4];
    run_flow_item<S>(it, row_at(row < it.rows ? row : 0), smem, acc);
    float size[S::kTiles][2];
#pragma unroll
    for (int j = 0; j < S::kTiles; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) size[j][h] = fabsf(__half2float(__ldg(sizes + out_col + 16 * j + 8 * h)));
    each_row<S>(acc, it.rows, [&](int r, const int (&sum)[S::kTiles][2]) {
      const FlowInputFit in = fresh(reinterpret_cast<const FlowInputFit*>(row_at(r) + kIntermediate));
      const float offset = S::Spec::kCentre * in.sum, scale = __fmul_rn(in.scale, f.down_unit);
      float* const out = f.out + (first + r) * F::kHiddenDim + out_col;
#pragma unroll
      for (int j = 0; j < S::kTiles; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          out[16 * j + 8 * h] = (static_cast<float>(sum[j][h]) - offset) * __fmul_rn(scale, size[j][h]);
    });
  });
}

// Sums of gate or up of one tile over a part of the inputs. The last blocks of a tile open it.
template <int kHidden, int kIntermediate, int kParts>
__device__ __forceinline__ void flow_gate_up(const FlowParams& f, const FlowTile& tile, int64_t item,
                                             uint32_t smem, float* values) {
  using F = Flow<kHidden, kIntermediate, kParts>;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, row = tid >> 2;
  int rest = static_cast<int>(item % F::kGateUpBlocks);
  const int part = rest / (2 * F::kColBlocks);
  rest %= 2 * F::kColBlocks;
  const int up = rest / F::kColBlocks;
  const int64_t trellis = up ? tile.up : tile.gate;
  const FlowItem it{trellis, tile.rows, rest % F::kColBlocks, part, missing_blocks(trellis)};
  if (it.column_block >= F::kColBlocks - it.missing) return;
  const auto row_at = [&](int r) { return f.in + int64_t(tile.tokens >> (8 * r) & 255) * op_row_bytes(F::kHiddenDim); };
  const int out_col = (it.column_block * 8 + 2 * (tid >> 5)) * 16 + (lane >> 2);
  with_code(it.trellis, [&](auto code) {
    using S = typename F::template GateUp<decltype(code)::value>;
    int acc[S::kTiles][4];
    run_flow_item<S>(it, row_at(row < it.rows ? row : 0), smem, acc);
    each_row<S>(acc, it.rows, [&](int r, const int (&sum)[S::kTiles][2]) {
      int* const out = f.sums + (((int64_t(tile.first) + r) * 2 + up) * kParts + part) * kIntermediate + out_col;
#pragma unroll
      for (int j = 0; j < S::kTiles; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) out[16 * j + 8 * h] = sum[j][h];
    });
  });

  // The last blocks of a tile to come here open one row each, once all are done. What they need for that
  // comes along with the count.
  __shared__ int finished;
  __shared__ TileFacts facts;
  int* const done = &f.tiles[item / F::kGateUpBlocks].done;
  const int blocks = 2 * (F::kColBlocks - it.missing) * kParts;
  __threadfence();
  __syncthreads();
  if (tid < 9) facts.parts[tid] = f.pointers[int64_t(tile.expert) * 9 + tid];
  if (tid < it.rows) facts.in[tid] = *reinterpret_cast<const FlowInputFit*>(row_at(tid) + F::kHiddenDim);
  if (tid == 127) finished = atomicAdd(done, 1) + 1;
  __syncthreads();
  const int r0 = blocks - finished;
  if (r0 >= it.rows) return;
  int place = 0;
  if (tid == 0) {
    if (r0 == 0) {
      place = atomicAdd(f.header + 1, 1);
    } else {
      while (fresh(done) < blocks) asm volatile("nanosleep.u32 64;");
    }
  }
  __syncthreads();
  __threadfence();
  int opened_here = 0;
  for (int r = r0; r < it.rows; r += blocks) {
    if (opened_here > 0) __syncthreads();
    open_row<kIntermediate, kParts>(f, tile, r, facts, it.missing, values);
    ++opened_here;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    // The place of the tile on the list, from the block that came last, and the rows that are open.
    const uint32_t mine = (static_cast<uint32_t>(place) << 8) + static_cast<uint32_t>(opened_here);
    const uint32_t all = atomicAdd(&f.tiles[item / F::kGateUpBlocks].open, mine) + mine;
    if (static_cast<int>(all & 255u) == it.rows) {
      const auto put = [](int64_t* at, int64_t word) {
        atomicExch(reinterpret_cast<unsigned long long*>(at), static_cast<unsigned long long>(word));
      };
      place = static_cast<int>(all >> 8);
      put(&f.opened[place].trellis, facts.parts[6]);
      put(&f.opened[place].sizes, FlowOpened::pack(facts.parts[8], tile.first, tile.rows));
    }
  }
}

// Seven blocks of up to 72 registers per thread fit an SM.
template <int kHidden, int kIntermediate, int kParts>
__global__ void __launch_bounds__(Flow<kHidden, kIntermediate, kParts>::kThreads, 7) fitq_flow_kernel(FlowParams f) {
  using F = Flow<kHidden, kIntermediate, kParts>;
  extern __shared__ __align__(16) unsigned char gemm_shared[];
  const uint32_t smem = smem_address(gemm_shared);
  const int64_t block = blockIdx.x;
  // Both loads at once, though blocks of down have no use for the second.
  const FlowTile tile = f.tiles[min(block / F::kGateUpBlocks, int64_t(f.max_tiles) - 1)];
  const int64_t tiles = f.header[0], gate_up_blocks = tiles * F::kGateUpBlocks;
  if (block < gate_up_blocks) {
    flow_gate_up<kHidden, kIntermediate, kParts>(f, tile, block, smem, reinterpret_cast<float*>(gemm_shared));
  } else if (block < gate_up_blocks + tiles * F::kDownBlocks) {
    flow_down<kHidden, kIntermediate, kParts>(f, block - gate_up_blocks, smem);
  }
}

}  // namespace onecat::fitq::detail
