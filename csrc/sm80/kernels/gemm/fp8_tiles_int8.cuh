// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Prompt steps of onecat_gemm_fp8_tiles in whole numbers: E2M3 matrices times INT8
// inputs on the tensor cores, about twice as fast as in FP16.
//   - Inputs: a launch of its own writes them as INT8 with one unit per token and part of the
//     columns. On the way through a row the sums change to the unit of the next part.
//   - Weights: an E2M3 code times its scale is a whole number of up to 60 times a power of two.
//     With one unit per row the blocks of 32 columns with the two largest scales stay exact. They
//     are unpacked once per step: in the loop that would take as long as the products.
// No sum can leave 32 bits, see kLeastRms.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.
#pragma once

#include "fp8_tiles_kernels.cuh"

namespace onecat::fp8_tiles {

// ---- Inputs: FP16 -> INT8 ----

constexpr int kMostBlocks = 128;  // of 64 columns per row: k <= 8,192
constexpr int kMostPartShift = 3;  // a unit for at most 512 columns, see next_unit
// The unit of a part is a 127th of its largest value, or of this much if that is more: twice the
// token's RMS value. A sum in any unit then stays below |x| / unit * |w| = sqrt(k) * 63.5 *
// sqrt(k) * 120 < 2^26 for k <= 8,192.
constexpr float kLeastRms = 2.0f;
constexpr float kWhole = 12582912.0f;  // 1.5 * 2^23: the low bits of kWhole + i are the number i
constexpr uint32_t kWholeBits = 0x4B400000u;

struct InputsK {
  const half* x;
  int64_t ldx;
  uint4* codes;  // [m, k] INT8, see four_codes
  // [m / 2, parts, 2]: r = unit of the part before / unit of this part, and kWhole * (1 - r)
  float2* steps;
  float* units;  // [m]: of the last part
  int m;
  int blocks;      // k / 64
  int part_shift;  // log2(blocks per part)
};

__host__ __device__ __forceinline__ int parts_of(int blocks, int part_shift) {
  return (blocks + (1 << part_shift) - 1) >> part_shift;
}

__device__ __forceinline__ float low_half(uint32_t v) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(v)));
}

__device__ __forceinline__ float high_half(uint32_t v) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(v >> 16)));
}

__device__ __forceinline__ float largest(uint32_t v) {
  return fmaxf(fabsf(low_half(v)), fabsf(high_half(v)));
}

__device__ __forceinline__ float square(uint32_t v) {
  const float a = low_half(v), b = high_half(v);
  return a * a + b * b;
}

// Of 16 columns the tensor cores want pair c of the first eight beside pair c of the others,
// because E2M3::pairs brings the weights like that.
__device__ __forceinline__ uint32_t four_codes(uint32_t near, uint32_t far, float per_unit) {
  const uint32_t a = __float_as_uint(fmaf(low_half(near), per_unit, kWhole));
  const uint32_t b = __float_as_uint(fmaf(high_half(near), per_unit, kWhole));
  const uint32_t c = __float_as_uint(fmaf(low_half(far), per_unit, kWhole));
  const uint32_t d = __float_as_uint(fmaf(high_half(far), per_unit, kWhole));
  return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}

__device__ __forceinline__ float largest(const uint4& v) {
  return fmaxf(fmaxf(largest(v.x), largest(v.y)), fmaxf(largest(v.z), largest(v.w)));
}

__device__ __forceinline__ float square(const uint4& v) {
  return square(v.x) + square(v.y) + square(v.z) + square(v.w);
}

constexpr int kPrepareWarps = 8;
constexpr int kRowWarps = 4;                              // keep a whole row in their registers
constexpr int kRounds = kMostBlocks / (kRowWarps * 8);    // of 2,048 columns, 16 per lane
constexpr int kRowFloats = 2 * kMostBlocks + kRowWarps;   // shared memory of a row
constexpr int kPrepareRows = kPrepareWarps / kRowWarps;   // per CTA

__device__ __forceinline__ void turn_rows(const InputsK& p, float* smem, int cta) {
  const int tid = static_cast<int>(threadIdx.x) % (kRowWarps * 32);
  const int mine = static_cast<int>(threadIdx.x) / (kRowWarps * 32);
  const int row = cta * kPrepareRows + mine;
  const bool live = row < p.m;  // else a copy of the last one, for its place beside it in `steps`
  float* const most = smem + mine * kRowFloats;  // of every block
  float* const unit = most + kMostBlocks;        // of every part
  float* const squares = unit + kMostBlocks;
  const int own = tid >> 2;  // block of the first round

  const uint4* const x =
      reinterpret_cast<const uint4*>(p.x + min(row, p.m - 1) * p.ldx) + tid * 2;
  uint4 v[kRounds][2];
#pragma unroll
  for (int i = 0; i < kRounds; ++i) {
    v[i][0] = v[i][1] = make_uint4(0u, 0u, 0u, 0u);
    if (own + i * kRowWarps * 8 < p.blocks)
      v[i][0] = x[i * kRowWarps * 64], v[i][1] = x[i * kRowWarps * 64 + 1];
  }
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kRounds; ++i) {
    float top = fmaxf(largest(v[i][0]), largest(v[i][1]));
    sum += square(v[i][0]) + square(v[i][1]);
    top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
    top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
    if ((tid & 3) == 0) most[own + i * kRowWarps * 8] = top;
  }
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, s);
  if ((tid & 31) == 0) squares[tid >> 5] = sum;
  __syncthreads();

  sum = 0.0f;
#pragma unroll
  for (int w = 0; w < kRowWarps; ++w) sum += squares[w];
  const float rms = sqrtf(sum / static_cast<float>(p.blocks * kCols));
  const int parts = parts_of(p.blocks, p.part_shift);
  if (tid < parts) {
    float f = fmaxf(kLeastRms * rms, 1e-30f);
    for (int u = tid << p.part_shift; u < min((tid + 1) << p.part_shift, p.blocks); ++u)
      f = fmaxf(f, most[u]);
    unit[tid] = f * (1.0f / 127.0f);
  }
  __syncthreads();
  if (tid == 0) {
    float before = 0.0f;
    for (int q = 0; q < parts; q += 4) {
      float4 f = *reinterpret_cast<const float4*>(unit + q);
      f.x = fmaxf(f.x, 0.5f * before);
      f.y = fmaxf(f.y, 0.5f * f.x);
      f.z = fmaxf(f.z, 0.5f * f.y);
      f.w = before = fmaxf(f.w, 0.5f * f.z);
      *reinterpret_cast<float4*>(unit + q) = f;
    }
  }
  __syncthreads();
  if (tid < parts) {
    const float r = tid == 0 ? 1.0f : unit[tid - 1] / unit[tid];
    p.steps[(static_cast<int64_t>(row >> 1) * parts + tid) * 2 + (row & 1)] =
        make_float2(r, kWhole * (1.0f - r));
  }
  if (!live) return;
  // Numbers that are none, or infinite, still show in the token's results.
  if (tid == 0) p.units[row] = unit[parts - 1] + 0.0f * rms;
  uint4* const codes = p.codes + static_cast<int64_t>(row) * p.blocks * 4 + tid;
#pragma unroll
  for (int i = 0; i < kRounds; ++i) {
    const int at = own + i * kRowWarps * 8;
    if (at >= p.blocks) break;
    const float per_unit = 1.0f / unit[at >> p.part_shift];
    const uint4 &a = v[i][0], &b = v[i][1];
    codes[i * kRowWarps * 32] =
        make_uint4(four_codes(a.x, b.x, per_unit), four_codes(a.y, b.y, per_unit),
                   four_codes(a.z, b.z, per_unit), four_codes(a.w, b.w, per_unit));
  }
}

// ---- Weights: E2M3 -> INT8 ----

constexpr int kInt8Vecs = 128;  // uint4 per block of 32 rows and 64 columns

struct WeightsK {
  const char* tiles;
  // [tiles, blocks, 4, 32]: a lane's factors for rows 16 * (i / 2) and columns 32 * (i % 2)
  uint4* codes;
  float* units;  // [n]
  int num_tiles;
  int blocks;
};

// FP16 factors for four rows, twice each: a code read as FP16 (its value * 2^-17) times this has
// the whole number of the row's unit in units of 2^-24. `e`: stored exponents, `base`: 0x89 in
// every byte less the row's largest exponent. Byte j of the sum is 137 - d for a scale 2^d below
// the row's largest one; the factor is 2^(-6 - d), and zero beyond d = 9.
__device__ __forceinline__ void row_factors(uint32_t (&f)[4], uint32_t e, uint32_t base) {
  const uint32_t a = e + base;
  const uint32_t near = a & 0x80808080u;
  const uint32_t field = (a & (near - (near >> 7))) << 2;
  f[0] = __byte_perm(field, 0u, 0x0404);
  f[1] = __byte_perm(field, 0u, 0x1414);
  f[2] = __byte_perm(field, 0u, 0x2424);
  f[3] = __byte_perm(field, 0u, 0x3434);
}

// A CTA turns one tile, its warps share the blocks.
__device__ __forceinline__ void unpack_tile(const WeightsK& p, float* smem, int cta) {
  uint8_t* const most = reinterpret_cast<uint8_t*>(smem);  // [warps, rows]
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int64_t tile = cta;
  const char* const at = p.tiles + tile * p.blocks * E2M3::kBytes;
  constexpr int kAtE = E2M3::kCodeVecs * 512;

  // The largest exponent of every row, first of a warp's blocks. Lane L: rows 8 * j + g.
  int top[4] = {0, 0, 0, 0};
  const int first = warp * p.blocks / kPrepareWarps, last = (warp + 1) * p.blocks / kPrepareWarps;
  for (int u = first + (lane & 3); u < last; u += 4) {
    const uint2 e = reinterpret_cast<const uint2*>(at + static_cast<int64_t>(u) * E2M3::kBytes +
                                                   kAtE)[g];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      top[j] = max(top[j], max(static_cast<int>((e.x >> (8 * j)) & 0xFFu),
                               static_cast<int>((e.y >> (8 * j)) & 0xFFu)));
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    top[j] = max(top[j], __shfl_xor_sync(0xFFFFFFFFu, top[j], 1));
    top[j] = max(top[j], __shfl_xor_sync(0xFFFFFFFFu, top[j], 2));
    if ((lane & 3) == 0) most[warp * kRows + 8 * j + g] = static_cast<uint8_t>(top[j]);
  }
  __syncthreads();
  uint32_t base = 0x89898989u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int e = 0;
#pragma unroll
    for (int w = 0; w < kPrepareWarps; ++w)
      e = max(e, static_cast<int>(most[w * kRows + 8 * j + g]));
    base -= static_cast<uint32_t>(e) << (8 * j);
    // A whole number of 1 is worth 2^(e - 145), see E2M3::pair_bits.
    if (warp == 0 && (lane & 3) == 0)
      p.units[tile * kRows + 8 * j + g] = __uint_as_float(static_cast<uint32_t>(e - 18) << 23);
  }

  uint4* const to = p.codes + tile * p.blocks * kInt8Vecs + lane;
  const int own = lane ^ ((lane >> 1) & 4);
  for (int u = first; u < last; ++u) {
    const char* const block = at + static_cast<int64_t>(u) * E2M3::kBytes;
    const uint4* const from = reinterpret_cast<const uint4*>(block) + own;
    const uint2 ev = reinterpret_cast<const uint2*>(block + kAtE)[g];
    E2M3 codes;
    uint32_t a[2][2][4];
#pragma unroll
    for (int half64 = 0; half64 < 2; ++half64) {
      uint32_t f[4];
      row_factors(f, half64 == 0 ? ev.x : ev.y, base);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint32_t v[4][2];
        codes.pairs(v, from, half64 * 2 + i);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          // 1.5 * 2^-14: the low byte of a sum is the whole number.
          const uint32_t near = sm8_hfma2u_fp16(v[j][0], f[j], 0x06000600u);
          const uint32_t far = sm8_hfma2u_fp16(v[j][1], f[j], 0x06000600u);
          a[j >> 1][half64][2 * i + (j & 1)] = __byte_perm(near, far, 0x6420);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t (&v)[4] = a[i >> 1][i & 1];
      to[u * kInt8Vecs + i * 32] = make_uint4(v[0], v[1], v[2], v[3]);
    }
  }
}

struct PrepareK {
  InputsK inputs[ONECAT_FP8_TILES_MAX_PARTS];
  WeightsK weights[ONECAT_FP8_TILES_MAX_PARTS];
  int num_inputs;
  int num_weights;
};

// Inputs first, then tiles. Together they take a launch less than on their own.
__global__ __launch_bounds__(kPrepareWarps * 32) void fp8_tiles_prepare_int8_kernel(
    const PrepareK p) {
  __shared__ __align__(16) float smem[kPrepareRows * kRowFloats];
  int cta = static_cast<int>(blockIdx.x), i = 0, count = 0;
#pragma unroll 1
  for (; i < p.num_inputs; ++i, cta -= count) {
    count = (p.inputs[i].m + kPrepareRows - 1) / kPrepareRows;
    if (cta < count) break;
  }
  if (i < p.num_inputs) {
    const InputsK in = p.inputs[i];
    turn_rows(in, smem, cta);
  } else {
#pragma unroll 1
    for (i = 0; i < p.num_weights - 1 && cta >= p.weights[i].num_tiles; ++i)
      cta -= p.weights[i].num_tiles;
    const WeightsK in = p.weights[i];
    unpack_tile(in, smem, cta);
  }
}

// ---- Matrix ----

struct CodesK {
  const uint4* weights;
  const float* row_units;
  const uint4* codes;
  const float2* steps;
  const float* units;
  int part_shift;
};

struct Int8Params {
  Params base;
  CodesK inputs[ONECAT_FP8_TILES_MAX_PARTS];
};

// W tiles per CTA, ST ring stages, up to MOST groups of 8 tokens per CTA.
template <int W, int ST, int MOST>
struct Int8Shape {
  static constexpr int kTok = 8 * MOST;
  static constexpr int kOffX = W * kInt8Vecs;
  static constexpr int kOffS = kOffX + 4 * kTok;
  static constexpr int kSlot = kOffS + kTok / 2;
  static constexpr int kRing = ST * kSlot * 16;
  static constexpr int kResults = W * kTok * kRows * 4;
  static constexpr int kSmem = kRing > kResults ? kRing : kResults;
};

__device__ __forceinline__ void mma_int8(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float whole(uint32_t v) {
  return static_cast<float>(static_cast<int32_t>(v - kWholeBits));
}

// A sum i is kept as kWholeBits + i. Read as FP32 that is the number kWhole + i while |i| < 2^22,
// so that one multiply-add takes it to another unit. In that range all bits above the 23 low ones
// are those of kWhole. Few sums ever leave it, and bit 23 tells, because none gets further than
// 3 * 2^22 below or above in one go: a part adds at most 512 * 127 * 120 < 2 * 2^22, and a unit is
// at least half of the one before (then a sum is at most doubled).
template <int G>
__device__ __forceinline__ bool beyond(const uint32_t (&acc)[G][2][4]) {
  uint32_t any = 0u;
#pragma unroll
  for (int b = 0; b < G; ++b)
#pragma unroll
    for (int h = 0; h < 2; ++h) any |= acc[b][h][0] | acc[b][h][1] | acc[b][h][2] | acc[b][h][3];
  return (any & 0x00800000u) != 0u;
}

// Whether a sum is in the usual range. Unlike bit 23 alone this holds however far it is.
__device__ __forceinline__ bool is_usual(uint32_t at) { return (at >> 23) == (kWholeBits >> 23); }

// Takes the sums to the unit of the next part. `far`: some of them are beyond the usual range. Which tokens share a CTA
// depends on their number and on the SMs of the card. So a sum in the usual range goes through the same multiply-add
// whatever its neighbors are like: a second way to round it would give the cards of a stage different results.
template <int G>
__device__ __forceinline__ void next_unit(uint32_t (&acc)[G][2][4], const float4* steps,
                                          bool* far) {
  if (*far || beyond(acc)) {
    float most = 0.0f;
#pragma unroll
    for (int b = 0; b < G; ++b) {
      const float4 step = steps[b * 4];  // of the two tokens of this lane
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        uint32_t& at = acc[b][v >> 2][v & 3];
        const float r = (v & 1) != 0 ? step.z : step.x, rest = (v & 1) != 0 ? step.w : step.y;
        const float i = rintf(is_usual(at) ? fmaf(__uint_as_float(at), r, rest) - kWhole : whole(at) * r);
        most = fmaxf(most, fabsf(i));
        at = kWholeBits + static_cast<uint32_t>(static_cast<int32_t>(i));
      }
    }
    *far = most >= 4194304.0f;
    return;
  }
#pragma unroll
  for (int b = 0; b < G; ++b) {
    const float4 step = steps[b * 4];
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      uint32_t& at = acc[b][v >> 2][v & 3];
      at = __float_as_uint(fmaf(__uint_as_float(at), (v & 1) != 0 ? step.z : step.x,
                                (v & 1) != 0 ? step.w : step.y));
    }
  }
  if (!beyond(acc)) return;
  float most = 0.0f;
#pragma unroll
  for (int b = 0; b < G; ++b)
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      uint32_t& at = acc[b][v >> 2][v & 3];
      const float i = rintf(__uint_as_float(at) - kWhole);
      most = fmaxf(most, fabsf(i));
      at = kWholeBits + static_cast<uint32_t>(static_cast<int32_t>(i));
    }
  *far = most >= 4194304.0f;
}

// Where the result for a token and a row lies in a tile's shared memory, [tokens, 32] FP32. A lane
// writes one number at a time for four tokens per warp and reads eight rows of a token in two
// goes: in this order neither meets another lane in the same bank.
__device__ __forceinline__ int place(int token, int row) {
  return token * kRows + (row ^ (((token >> 1) & 3) << 3) ^ ((token & 1) << 2));
}

// Stops at the largest number, but keeps what is none.
__device__ __forceinline__ uint32_t two_halves(float a, float b) {
  const uint32_t top = 0x7BFF7BFFu, bottom = 0xFBFFFBFFu;  // kMostHalf and its negative
  half2 v = __floats2half2_rn(a, b);
  v = __hmax2_nan(v, *reinterpret_cast<const half2*>(&bottom));
  v = __hmin2_nan(v, *reinterpret_cast<const half2*>(&top));
  return *reinterpret_cast<const uint32_t*>(&v);
}

// The results of a tile for up to 8 * G tokens. Four lanes per token, each with 8 rows or pairs.
template <int G>
__device__ __forceinline__ void write_rows(const PartK& q, const float* from, int tile, int row0,
                                           int m, int lane) {
  const int flags = q.flags;
  const bool pairs = (flags & (kSwiglu | kPairSum)) != 0;
  const int outputs = pairs ? 16 : 32;
  const int at8 = (lane & 3) * 8;
  if (at8 >= outputs) return;
  for (int token = lane >> 2; token < m; token += 8) {
    float4 y[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      y[i] = *reinterpret_cast<const float4*>(from + place(token, at8 + 4 * i));
      if (pairs) {
        const float4 z = *reinterpret_cast<const float4*>(from + place(token, at8 + 16 + 4 * i));
        y[i] = (flags & kSwiglu) != 0
                   ? make_float4(silu(y[i].x) * z.x, silu(y[i].y) * z.y, silu(y[i].z) * z.z,
                                 silu(y[i].w) * z.w)
                   : make_float4(y[i].x + z.x, y[i].y + z.y, y[i].z + z.z, y[i].w + z.w);
      }
    }
    const int64_t at = static_cast<int64_t>(row0 + token) * q.ldo + tile * outputs + at8;
    if ((flags & kFp32) != 0) {
      float4* const to = reinterpret_cast<float4*>(static_cast<float*>(q.out) + at);
      to[0] = y[0], to[1] = y[1];
      continue;
    }
    uint4* const to = reinterpret_cast<uint4*>(static_cast<half*>(q.out) + at);
    if ((flags & kAdd) != 0) {
      const uint4 old = *to;
      y[0].x += low_half(old.x), y[0].y += high_half(old.x);
      y[0].z += low_half(old.y), y[0].w += high_half(old.y);
      y[1].x += low_half(old.z), y[1].y += high_half(old.z);
      y[1].z += low_half(old.w), y[1].w += high_half(old.w);
    }
    *to = make_uint4(two_halves(y[0].x, y[0].y), two_halves(y[0].z, y[0].w),
                     two_halves(y[1].x, y[1].y), two_halves(y[1].z, y[1].w));
  }
}

template <int W, int ST, int MOST, int G>
__device__ __forceinline__ void int8_block(const Int8Params& p, uint4* smem, int part, int row0,
                                           int m) {
  using S = Int8Shape<W, ST, MOST>;
  const PartK& q = p.base.parts[part];
  const CodesK& in = p.inputs[part];
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c4 = lane & 3;
  const int blocks = q.blocks;
  const int tile = (static_cast<int>(blockIdx.y) - q.first_cta) * W + warp;
  const bool live = tile < q.num_tiles;

  const uint4* pw =
      in.weights + (live ? static_cast<int64_t>(tile) * blocks * kInt8Vecs : 0) + lane;
  // The inputs of a stage are shared out among all threads: 16 bytes of a token each. Rows beyond
  // the last token repeat it.
  constexpr int kCopies = (4 * S::kTok + W * 32 - 1) / (W * 32);
  const uint4* px[kCopies];
  uint32_t d_x[kCopies];
#pragma unroll
  for (int i = 0; i < kCopies; ++i) {
    const int v = tid + i * W * 32, row = v >> 2;
    px[i] = row < 8 * G
                ? in.codes + static_cast<int64_t>(row0 + min(row, m - 1)) * blocks * 4 + c4
                : nullptr;
    d_x[i] = static_cast<uint32_t>((S::kOffX + row * 4 + (c4 ^ ((row >> 1) & 3))) * 16);
  }
  const bool steps_here = tid < 4 * G;
  const float2* ps = in.steps + static_cast<int64_t>(row0 / 2 + min(tid, (m - 1) / 2)) *
                                    parts_of(blocks, in.part_shift) * 2;
  const uint32_t d_w = static_cast<uint32_t>((warp * kInt8Vecs + lane) * 16);
  const uint32_t d_s = static_cast<uint32_t>((S::kOffS + tid) * 16);
  constexpr uint32_t kStageB = S::kSlot * 16;
  const int in_part = (1 << in.part_shift) - 1;

  uint32_t w_stage = 0;
  int next = 0;
  auto issue = [&]() {
    if (next < blocks) {
      const uint32_t dst = ring + w_stage;
      if (live) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sm8_cp16(dst + d_w + static_cast<uint32_t>(i * 512), pw + i * 32);
      }
#pragma unroll
      for (int i = 0; i < kCopies; ++i) {
        if (px[i] == nullptr) continue;
        sm8_cp16(dst + d_x[i], px[i]);
        px[i] += 4;
      }
      if (steps_here && (next & in_part) == 0) {
        sm8_cp16(dst + d_s, ps);
        ps += 2;
      }
      pw += kInt8Vecs;
      ++next;
    }
    sm8_cp_commit();
    w_stage = (w_stage + kStageB == ST * kStageB) ? 0u : (w_stage + kStageB);
  };
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) issue();

  const int r_w = warp * kInt8Vecs + lane;
  const uint32_t r_x = static_cast<uint32_t>(
      (S::kOffX + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16);

  uint32_t acc[G][2][4];
#pragma unroll
  for (int b = 0; b < G; ++b)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[b][h][v] = kWholeBits;

  bool far = false;
  uint32_t r_stage = 0;
  for (int u = 0; u < blocks; ++u) {
    sm8_cp_wait<ST - 2>();
    __syncthreads();
    issue();
    if (live) {
      const uint4* const stage = smem + r_stage / 16;
      if (u != 0 && (u & in_part) == 0)
        next_unit(acc, reinterpret_cast<const float4*>(stage + S::kOffS) + c4, &far);
      uint32_t a[2][2][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 v = stage[r_w + i * 32];
        uint32_t (&t)[4] = a[i >> 1][i & 1];
        t[0] = v.x, t[1] = v.y, t[2] = v.z, t[3] = v.w;
      }
#pragma unroll
      for (int b = 0; b < G; ++b) {
        uint32_t x[4];
        sm8_ldsm4(ring + r_stage + r_x + static_cast<uint32_t>(b * 512), x);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          mma_int8(acc[b][h], a[h][0], x[0], x[1]);
          mma_int8(acc[b][h], a[h][1], x[2], x[3]);
        }
      }
    }
    r_stage = (r_stage + kStageB == ST * kStageB) ? 0u : (r_stage + kStageB);
  }
  sm8_cp_wait<0>();
  if (!live) return;

  float row_unit[4], unit[2 * G];
#pragma unroll
  for (int j = 0; j < 4; ++j) row_unit[j] = in.row_units[tile * kRows + 8 * j + g];
#pragma unroll
  for (int i = 0; i < 2 * G; ++i) unit[i] = in.units[row0 + min(i / 2 * 8 + 2 * c4 + i % 2, m - 1)];

  // Through shared memory, so that a lane stores the results of 8 rows for one token at once.
  float* const mine = reinterpret_cast<float*>(smem) + warp * (kRows * 8 * G);
  const bool usual = !far && !beyond(acc);  // else a slower conversion
  __syncthreads();
#pragma unroll
  for (int b = 0; b < G; ++b)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int t = i & 1, j = (i >> 1) & 1, h = i >> 2;
      const uint32_t v = acc[b][h][2 * j + t];
      const float sum = usual ? __uint_as_float(v) - kWhole : whole(v);
      mine[place(b * 8 + 2 * c4 + t, 16 * h + 8 * j + g)] =
          sum * (row_unit[2 * h + j] * unit[2 * b + t]);
    }
  __syncwarp();
  write_rows<G>(q, mine, tile, row0, m, lane);
}

constexpr int kFewestGroups = 3;  // Smaller blocks run as this one.

template <int W, int ST, int MOST, int G>
__device__ __forceinline__ void choose_block(const Int8Params& p, uint4* smem, int part, int row0,
                                             int m, int groups) {
  if constexpr (G == kFewestGroups) {
    int8_block<W, ST, MOST, G>(p, smem, part, row0, m);
  } else if (groups == G) {
    int8_block<W, ST, MOST, G>(p, smem, part, row0, m);
  } else {
    choose_block<W, ST, MOST, G - 1>(p, smem, part, row0, m, groups);
  }
}

// The CTAs along x share the tokens evenly, in groups of 8: their numbers differ by one at most.
template <int W, int ST, int MOST, int OCC>
__global__ __launch_bounds__(W * 32, OCC) void fp8_tiles_int8_kernel(const Int8Params p) {
  extern __shared__ __align__(128) uint4 smem[];
  const int part = find_part(p.base, static_cast<int>(blockIdx.y));
  const int groups = (p.base.m + 7) / 8;
  const int at = static_cast<int>(blockIdx.x), ctas = static_cast<int>(gridDim.x);
  const int first = at * groups / ctas;
  const int count = (at + 1) * groups / ctas - first;
  const int row0 = first * 8;
  choose_block<W, ST, MOST, MOST>(p, smem, part, row0, min(count * 8, p.base.m - row0), count);
}

// How many CTAs share `m` tokens where `slots` of them run at a time, `ctas` for every block of
// tokens: as few rounds over the card as the largest block allows, and then the smallest blocks
// that still take no more rounds.
inline int token_blocks(int m, int ctas, int slots, int most_groups) {
  const int groups = (m + 7) / 8;
  for (int rounds = 1;; ++rounds) {
    const int blocks = static_cast<int>(
        min(static_cast<int64_t>(groups), static_cast<int64_t>(rounds) * slots / ctas));
    if (blocks > 0 && (groups + blocks - 1) / blocks <= most_groups) return blocks;
  }
}

template <int W, int ST, int MOST, int OCC>
OnecatStatus launch_int8(const Int8Params& p, int ctas, int dev, cudaStream_t stream) {
  using S = Int8Shape<W, ST, MOST>;
  static std::atomic<uint32_t> mask{0u};
  int sms = 0;
  ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const int blocks = token_blocks(p.base.m, ctas, sms * OCC, MOST);
  return launch(fp8_tiles_int8_kernel<W, ST, MOST, OCC>, mask, S::kSmem, W * 32,
                dim3(static_cast<unsigned int>(blocks), static_cast<unsigned int>(ctas)), p, dev,
                stream);
}

}  // namespace onecat::fp8_tiles
