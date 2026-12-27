// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 2.0 SM70 GEMM of the prompt steps, on the tensor cores. A block takes up to 64
// rows of an expert, so the weights are unpacked once for all of them, and each of its warps 32
// outputs. Gate and up read the same rows, so half of the warps take either.
//
// mma.m8n8k4 is four independent 8 x 8 x 4 products, one per quad = lane / 4 % 4. In its product a
// lane brings row r = lane % 4 + 4 * (lane / 16) of both operands with all four inner values: four
// weights of an output, which is one step of the trellis, and four inputs of a row. Of the result it
// has the outputs (lane & 1) + 2 * (e >> 1 & 1) + 4 * (lane / 16) and the rows
// (lane & 2) + (e & 1) + 4 * (e >> 2), e = 0..7.
//
// Weights (0 to 57) and inputs (1 to 255, as they count from -128) are FP16 denormals: the integers
// themselves, in units of 2^-24. A product counts in 2^-48, and FP32 sums of it are exact below 2^24
// units. That is why the part of the 128 leaves the sums after every 1,024 inputs.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include "fitq_gemm.cuh"

namespace onecat::fitq::detail {

template <int K, int N, bool Pair, Code C>
struct RowsShape {
  using Spec = CodeSpec<C>;
  static constexpr Code kCode = C;
  static constexpr int kK = K;
  static constexpr int kN = N;
  static constexpr bool kPair = Pair;
  static constexpr int kProjections = 1;  // a block's number does not name one
  static constexpr int kStrideProjs = Pair ? 2 : 1;
  static constexpr int kWarps = 8;
  static constexpr int kThreads = 32 * kWarps;
  static constexpr int kOccupancy = 2;
  static constexpr int kPieceTiles = Pair ? kWarps : 2 * kWarps;  // neighbouring tiles of a block
  static constexpr int kTilesN = N / 16;
  static constexpr int kColBlocks = kTilesN / kPieceTiles;
  static constexpr int kInputs = 64;  // of a stage
  static constexpr int kStages = K / kInputs;
  static constexpr int kStride = kTilesN * Spec::kW;  // words from one input tile to the next
  static constexpr int64_t kOpRowBytes = op_row_bytes(K);
  static constexpr int64_t kPosOpBytes = int64_t(kStrideProjs) * kOpRowBytes;
  static_assert(kTilesN % kPieceTiles == 0 && K % kInputs == 0);
  static_assert(4 * kLargeTileRows == kThreads);  // a thread brings 16 inputs of a row per stage
};

// Two stages of rows, the inputs as FP16: of every four the first and third side by side, then the
// second and fourth, which is how the products take them. With the gap behind each row, eight
// neighbours meet no bank twice.
constexpr int kRowPieces = 9;  // of 16 bytes: eight of inputs and the gap
struct RowsBuffer {
  uint4 piece[2][kLargeTileRows][kRowPieces];
};

// The same value, but new to the compiler, which else spends registers on what it knows about it.
template <class T>
__device__ __forceinline__ T anew(T v) {
  if constexpr (sizeof(T) == 8) {
    asm volatile("" : "+l"(v));
  } else {
    asm volatile("" : "+r"(v));
  }
  return v;
}

// The 16 weights of output m of a tile: steps 4 m to 4 m + 3 of its trellis.
template <Code C>
class OutputWeights {
 public:
  using Spec = CodeSpec<C>;
  static constexpr int kWords = Spec::kF == 0 ? 3 : 4;

  __device__ __forceinline__ OutputWeights(const uint32_t* tile, int m) : tile_(tile) {
    constexpr int kRing = 64 * Spec::kS;
    const int bit = ((4 * m + 1) * Spec::kS - 32 + kRing) % kRing;
    shifts_ = (bit & 31) + (Spec::kF == 1 ? (4 * (m & 1)) << 5 : 0);
    at_ = (Spec::kWC + (Spec::kF == 1 ? m >> 1 : m)) << 24;
#pragma unroll
    for (int i = 0; i < 3; ++i) at_ |= ((bit >> 5) + i) % Spec::kWC << (8 * i);
  }

  __device__ __forceinline__ void load(uint32_t (&w)[kWords]) const {
    const uint32_t at = anew(at_);
#pragma unroll
    for (int i = 0; i < kWords; ++i) w[i] = __ldg(tile_ + __byte_perm(at, 0u, 0x4440 + i));
  }
  __device__ __forceinline__ void advance(int words) { tile_ = anew(tile_ + words); }

  // The bits that hold the four states, the first state on top of `first`.
  struct States {
    uint32_t first, rest, fines;
  };
  __device__ __forceinline__ States states(const uint32_t (&w)[kWords]) const {
    States s{__funnelshift_l(w[1], w[0], shifts_), __funnelshift_l(w[2], w[1], shifts_), 0u};
    if constexpr (Spec::kF != 0) s.fines = w[3];
    if constexpr (Spec::kF == 1) s.fines >>= shifts_ >> 5;
    return s;
  }
  // The four weights of one state, in input order.
  __device__ __forceinline__ static uint32_t four(const States& s, int step) {
    static_assert(3 * Spec::kS < 32);
    const uint32_t bits = step == 0 ? s.first : __funnelshift_l(s.rest, s.first, step * Spec::kS);
    return four_weights<Spec>(bits, step, s.fines);
  }

 private:
  const uint32_t* tile_;
  uint32_t at_;      // a byte for each word of a load
  uint32_t shifts_;  // the lowest five bits for the states, which is all a funnel shift looks at
};

__device__ __forceinline__ void mma(float (&c)[8], const uint32_t (&a)[2], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, "
      "{%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a[0]), "r"(a[1]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t shared_address(const void* p) {
  uint64_t at;
  asm("cvta.to.shared.u64 %0, %1;" : "=l"(at) : "l"(p));
  return static_cast<uint32_t>(at);
}

// The bytes 0 and 2, or 1 and 3, of a word as two FP16 numbers.
__device__ __forceinline__ uint32_t even_bytes(uint32_t x) { return x & 0x00FF00FFu; }
__device__ __forceinline__ uint32_t odd_bytes(uint32_t x) { return __byte_perm(x, 0u, 0x4341); }

__device__ __forceinline__ uint4 shared_inputs(uint32_t at) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(at));
  return v;
}

// Four inputs of a row on their way into shared memory, counted from -128.
__device__ __forceinline__ void store_inputs(uint32_t at, uint32_t x) {
  x ^= 0x80808080u;
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};"
               : : "r"(at), "r"(even_bytes(x)), "r"(odd_bytes(x)) : "memory");
}

template <class S, int kGroups>
__device__ __forceinline__ void run_rows_tile(const GemmParams& p, const GemmItem& it,
                                              RowsBuffer* sm) {
  constexpr int kBuffer = kLargeTileRows * kRowPieces * sizeof(uint4);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3, r = (lane & 3) + ((lane & 16) >> 2);
  const int64_t trellis =
      p.pointers[int64_t(it.tile.x) * 9 + (S::kPair ? 3 * (warp >> 2) : 6)];
  const int tile =
      it.column_block * S::kPieceTiles + 2 * (S::kPair ? warp & 3 : warp) + (quad >> 1);
  OutputWeights<S::kCode> weights(
      static_cast<const uint32_t*>(untagged(trellis)) + int64_t(tile) * S::Spec::kW,
      8 * (quad & 1) + r);

  // A thread brings 16 inputs of a row per stage. It writes one buffer while it reads the other one;
  // then they change places.
  const int in = tid >> 2;
  const bool has_row = in < it.tile.z;
  const int64_t position = int64_t(it.tile.y) + (has_row ? in : 0);
  const uint32_t* src = reinterpret_cast<const uint32_t*>(
      p.operand + operand_row<S>(p, position, 0, 0).bytes + 16 * (tid & 3));
  uint32_t to = shared_address(&sm->piece[1][in][2 * (tid & 3)]);
#pragma unroll
  for (int i = 0; i < 4; ++i) store_inputs(to - kBuffer + 8 * i, has_row ? __ldg(src + i) : 0u);
  uint32_t at = shared_address(&sm->piece[0][r][0]);
  uint32_t ahead[OutputWeights<S::kCode>::kWords];
  weights.load(ahead);

  float sum[kGroups][8];
#pragma unroll
  for (int g = 0; g < kGroups; ++g)
#pragma unroll
    for (int e = 0; e < 8; ++e) sum[g][e] = 0.0f;
  int weight_sum = 0;  // of output m, since the 128 last left the sums

  for (int stage = 0; stage < S::kStages; ++stage) {
    __syncthreads();
    const bool more = stage + 1 < S::kStages;
    src = anew(src + S::kInputs / 4);
#pragma unroll 1  // unrolled it needs more registers
    for (int step = 0; step < 4; ++step) {
      const uint32_t next = has_row && more ? __ldg(src + step) : 0u;
      const auto states = weights.states(ahead);
#pragma unroll
      for (int half = 0; half < 2; ++half) {  // eight inputs at a time need fewer registers
        uint32_t a[2][2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const uint32_t q = weights.four(states, 2 * half + k);
          a[k][0] = even_bytes(q);
          a[k][1] = odd_bytes(q);
          weight_sum = dot_u8s8(q, 0x01010101u, weight_sum);
        }
        if (half == 1) {
          weights.advance(step < 3 || more ? S::kStride : 0);
          weights.load(ahead);
        }
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
          const uint4 x =
              shared_inputs(at + (g * 8 * kRowPieces + 2 * step + half) * sizeof(uint4));
          mma(sum[g], a[0], x.x, x.y);
          mma(sum[g], a[1], x.z, x.w);
        }
      }
      store_inputs(to + 8 * step, next);
    }
    const uint32_t turn = (stage & 1) ? -kBuffer : kBuffer;
    at += turn;
    to -= turn;
    if ((stage & 15) == 15 || stage + 1 == S::kStages) {
      const int other = __shfl_xor_sync(0xffffffffu, weight_sum, 2);
      constexpr float kUnits = 128.0f * 3.552713678800501e-15f;  // 128 * 2^-48
      const float low = static_cast<float>((lane & 2) ? other : weight_sum) * kUnits;
      const float high = static_cast<float>((lane & 2) ? weight_sum : other) * kUnits;
#pragma unroll
      for (int g = 0; g < kGroups; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) sum[g][e] -= (e & 2) ? high : low;
      weight_sum = 0;
    }
  }

  GemmItem same;
  const int thread = item_again<S>(p, &same);
  const int own_lane = thread & 31, own_warp = thread >> 5;
  const int first_tile =
      same.column_block * S::kPieceTiles + 2 * (S::kPair ? own_warp & 3 : own_warp);
  const int column =
      first_tile * 16 + 8 * ((own_lane >> 2) & 3) + (own_lane & 1) + 4 * (own_lane >> 4);
  const int slot = S::kPair ? own_warp >> 2 : 0;
  constexpr float kWhole = 281474976710656.0f;  // 2^48
  float size[2] = {1.0f, 1.0f};
  if constexpr (S::kPair) {
    const auto* const svh = reinterpret_cast<const __half*>(
        p.pointers[int64_t(same.tile.x) * 9 + slot * 3 + 2]) + column;
    size[0] = fabsf(__half2float(__ldg(svh)));
    size[1] = fabsf(__half2float(__ldg(svh + 2)));
  }
#pragma unroll
  for (int g = 0; g < kGroups; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = (i & 1) + 4 * (i >> 1), row = 8 * g + (own_lane & 2) + e;
      if (row >= same.tile.z) continue;
      const int64_t pos = int64_t(same.tile.y) + row;
      const OperandRow at = operand_row<S>(p, pos, slot, slot);
      const float low = sum[g][e] * kWhole, high = sum[g][e + 2] * kWhole;
      if constexpr (S::kPair) {
        const float offset =
            S::Spec::kCentre * *reinterpret_cast<const float*>(p.operand + at.bytes + S::kK);
        const float scale = __fmul_rn(p.unscale[at.unscale], p.unit);
        float* const out = p.out + (pos * 2 + slot) * S::kN + column;
        out[0] = (low - offset) * __fmul_rn(scale, size[0]);
        out[2] = (high - offset) * __fmul_rn(scale, size[1]);
      } else {
        // Words: four bytes take two outputs, eight outputs come as 0 2 1 3 4 6 5 7.
        const float2 fit = *reinterpret_cast<const float2*>(
            p.operand + at.bytes + word_fit_offset(S::kK));
        constexpr float kRound = 12582912.0f;  // 1.5 * 2^23 leaves the integer in the low bits
        const uint32_t w0 = __float_as_uint((low - fit.y) * fit.x + kRound);
        const uint32_t w1 = __float_as_uint((high - fit.y) * fit.x + kRound);
        auto* const out = reinterpret_cast<uint32_t*>(p.out) + (pos * S::kN + (column & ~3)) / 2;
        out[column & 1] = __byte_perm(w0, w1, 0x5410);
      }
    }
}

template <class S>
__device__ __forceinline__ void run_rows_item(const GemmParams& p, const GemmItem& it) {
  extern __shared__ __align__(16) unsigned char gemm_shared[];
  auto* const sm = reinterpret_cast<RowsBuffer*>(gemm_shared);
  switch ((it.tile.z + 7) >> 3) {
#define FITQ_GROUPS(G)              \
  case G:                           \
    run_rows_tile<S, G>(p, it, sm); \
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
  using Any = Of<Code::kFq2>;
};

// Gate and up of an expert have one code.
template <class M>
__global__ void __launch_bounds__(M::Any::kThreads, M::Any::kOccupancy)
    fitq_mixed_rows_kernel(GemmParams p) {
  GemmItem it;
  if (!item_of<typename M::Any>(p, blockIdx.x, &it)) return;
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

}  // namespace onecat::fitq::detail
