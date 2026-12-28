// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Partial sums in 8 bits between cards that only PCIe joins: the format on the wire.
//
// 16 numbers share a scale. A number travels as the byte round(value / scale) + 127, a scale as one byte too: the exponent and three
// mantissa bits of an FP32 number, rounded up so that no number lies more than 127 steps from zero. No byte of a message is ever 0xFF,
// so a buffer full of 0xFF shows what has not arrived yet. One rounding costs about 0.4 % of the rms of its numbers;
// a number is rounded two or three times on its way.
//
// A tile is what one warp handles: 512 numbers of a row, 16 per lane, as 32 uint4 with codes and 32 bytes with scales behind them.
#pragma once

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm::sum8 {

inline constexpr int kLaneNumbers = 16;
inline constexpr int kTileNumbers = 32 * kLaneNumbers;
inline constexpr int kTilePacks = 34;           // uint4 of a tile on the wire
inline constexpr uint32_t kScaleBase = 840u;    // scale code 0 is 2^-22
inline constexpr uint32_t kNotFinite = 254u;    // scale code of numbers that FP16 cannot hold
inline constexpr float kTooLarge = 65520.0f;    // rounds to infinity in FP16
inline constexpr float kRounder = 12582912.0f;  // 1.5 * 2^23: adding it leaves a whole number in the low bits

/// 16 numbers as they travel.
struct Packed {
  uint4 codes;
  uint32_t scale;
};

__device__ __forceinline__ float scale_value(uint32_t code) {
  return code == kNotFinite ? __uint_as_float(0x7FC00000u) : __uint_as_float((code + kScaleBase) << 20);
}

/// The low bytes of four registers in one.
__device__ __forceinline__ uint32_t join_bytes(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return __byte_perm(__byte_perm(a, b, 0x0040u), __byte_perm(c, d, 0x0040u), 0x5410u);
}

__device__ __forceinline__ Packed pack(const float (&v)[kLaneNumbers]) {
  // As whole numbers the magnitudes keep their order, with infinity and NaN above all others.
  uint32_t top = 0u;
#pragma unroll
  for (int i = 0; i < kLaneNumbers; ++i) top = max(top, __float_as_uint(v[i]) & 0x7FFFFFFFu);
  const float largest = __uint_as_float(top);
  Packed p;
  if (!(largest < kTooLarge)) {
    p.codes = make_uint4(0u, 0u, 0u, 0u);
    p.scale = kNotFinite;
    return p;
  }
  const uint32_t rounded_up = (__float_as_uint(largest * (1.0f / 127.0f)) + 0xFFFFFu) >> 20;
  p.scale = rounded_up > kScaleBase ? rounded_up - kScaleBase : 0u;
  const float steps = 1.0f / scale_value(p.scale);
  uint32_t q[kLaneNumbers];
#pragma unroll
  for (int i = 0; i < kLaneNumbers; ++i) q[i] = __float_as_uint(fmaf(v[i], steps, kRounder + 127.0f));
  p.codes = make_uint4(join_bytes(q[0], q[1], q[2], q[3]), join_bytes(q[4], q[5], q[6], q[7]),
                       join_bytes(q[8], q[9], q[10], q[11]), join_bytes(q[12], q[13], q[14], q[15]));
  return p;
}

/// Adds what `p` holds to `v`, or replaces `v` by it.
template <bool kAdd>
__device__ __forceinline__ void unpack(const Packed& p, float (&v)[kLaneNumbers]) {
  const float scale = scale_value(p.scale);
  const uint32_t words[4] = {p.codes.x, p.codes.y, p.codes.z, p.codes.w};
#pragma unroll
  for (int i = 0; i < kLaneNumbers; ++i) {
    // The byte under the exponent of `kRounder`.
    const uint32_t bits = __byte_perm(words[i >> 2], __float_as_uint(kRounder), 0x7640u | (i & 3));
    const float code = __uint_as_float(bits) - (kRounder + 127.0f);
    v[i] = kAdd ? fmaf(code, scale, v[i]) : code * scale;
  }
}

__device__ __forceinline__ void load16(const uint4* at, float (&v)[kLaneNumbers]) {
  const uint4 a = at[0], b = at[1];
  unpack_u4_to_f8(a, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
  unpack_u4_to_f8(b, v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
}

/// Adds the numbers of two packs to `v`.
__device__ __forceinline__ void add16(uint4 a, uint4 b, float (&v)[kLaneNumbers]) {
  add_u4_to_f8(a, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
  add_u4_to_f8(b, v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
}

// What surrounds a sum of rows of `width` numbers: `load` reads this rank's part of a row, `close` ends the row with the sum. What `close`
// reads comes from `before`, so that the small exchange can load it while it waits for the peers. A block handles one row, 16 numbers per
// lane, and every rank gets the same bits from the same sums. `room` is where the sums end up: rows of `width` FP16 numbers.

__device__ __forceinline__ size_t lane_at(size_t row, int width) {
  return row * static_cast<size_t>(width >> 3) + static_cast<size_t>(threadIdx.x) * 2u;
}

/// The end of a block: adds the sum to the residual stream and leaves the stream, normed, where this rank's part was.
struct NormStep {
  uint4* hidden;        // [rows, width] FP16
  uint4* residual;      // [rows, width] FP16 or null
  const uint4* weight;  // [width] FP16
  int32_t width;
  float eps;
  float weight_bias;

  struct Before {
    uint4 r0, r1, w0, w1;
  };

  uint4* room() const { return hidden; }
  /// The same from row `first` on.
  NormStep from(size_t first) const {
    NormStep s = *this;
    s.hidden += first * (width >> 3);
    if (residual != nullptr) s.residual += first * (width >> 3);
    return s;
  }
  __device__ __forceinline__ void load(size_t row, float (&v)[kLaneNumbers]) const { load16(hidden + lane_at(row, width), v); }
  __device__ __forceinline__ Before before(size_t row) const {
    Before e{};
    if (residual != nullptr) {
      e.r0 = residual[lane_at(row, width)];
      e.r1 = residual[lane_at(row, width) + 1u];
    }
    e.w0 = weight[threadIdx.x * 2u];
    e.w1 = weight[threadIdx.x * 2u + 1u];
    return e;
  }
  __device__ __forceinline__ void close(size_t row, const Before& e, float (&v)[kLaneNumbers]) const {
    const size_t at = lane_at(row, width);
    if (residual != nullptr) add16(e.r0, e.r1, v);
    const uint4 h0 = pack_f8_to_u4(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    const uint4 h1 = pack_f8_to_u4(v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
    if (residual != nullptr) {
      residual[at] = h0;
      residual[at + 1u] = h1;
    }
    const float squares = block_reduce_sum(sum_sq_u4(h0) + sum_sq_u4(h1));
    const float inv_rms = rsqrtf(squares / static_cast<float>(width) + eps);
    hidden[at] = norm_scale_u4(h0, e.w0, inv_rms, weight_bias);
    hidden[at + 1u] = norm_scale_u4(h1, e.w1, inv_rms, weight_bias);
  }
};

/// Nothing but the sum, for models whose next step is not a norm. This rank's part may be FP32, and may come in two pieces.
template <bool kPartFp32>
struct PlainStep {
  const void* part;   // [rows, width] FP16 or FP32
  const uint4* more;  // [rows, width] FP16, belongs to the part as well, or null
  uint4* out;         // [rows, width] FP16, may be `part` if that is FP16
  int32_t width;

  struct Before {};

  uint4* room() const { return out; }
  PlainStep from(size_t first) const {
    PlainStep s = *this;
    s.part = static_cast<const char*>(part) + first * width * (kPartFp32 ? 4u : 2u);
    if (more != nullptr) s.more += first * (width >> 3);
    s.out += first * (width >> 3);
    return s;
  }
  __device__ __forceinline__ void load(size_t row, float (&v)[kLaneNumbers]) const {
    const size_t at = lane_at(row, width);
    if constexpr (kPartFp32) {
      const float4* const from = static_cast<const float4*>(part) + at * 2u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 f = from[i];
        v[4 * i] = f.x;
        v[4 * i + 1] = f.y;
        v[4 * i + 2] = f.z;
        v[4 * i + 3] = f.w;
      }
    } else {
      load16(static_cast<const uint4*>(part) + at, v);
    }
    if (more != nullptr) add16(more[at], more[at + 1u], v);
  }
  __device__ __forceinline__ Before before(size_t) const { return {}; }
  __device__ __forceinline__ void close(size_t row, const Before&, float (&v)[kLaneNumbers]) const {
    const size_t at = lane_at(row, width);
    out[at] = pack_f8_to_u4(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    out[at + 1u] = pack_f8_to_u4(v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
  }
};

}  // namespace onecat::comm::sum8
