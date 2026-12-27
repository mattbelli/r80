// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Attention: what the sparse MLA needs around it: rotary angles, one matrix per head, context rows in
// 4 bits, inputs of the index search with rotary positions, and the gate of a repeated group of layers.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include "mla_sparse_int4.cuh"
#include "mla_sparse_lists.cuh"
#include "mla_sparse_tiles.cuh"

namespace onecat::mla_sparse {

constexpr int kPairs = 32;  // rotary pairs of a key: neighboring values, one angle each

__device__ __forceinline__ float2 rotate(float x, float y, float2 cs) {
  return make_float2(x * cs.x - y * cs.y, y * cs.x + x * cs.y);
}

// Rotates the 32 pairs at `x`, from pair `first` on in steps of `step`. In and out may be the same.
__device__ __forceinline__ void rotate_pairs(const uint32_t* x, uint32_t* out, const float2* cs, int first,
                                             int step) {
  for (int i = first; i < kPairs; i += step) {
    const uint32_t w = x[i];
    const float2 r = rotate(half_at(w, 0), half_at(w, 1), __ldg(cs + i));
    out[i] = half2_bits(r.x, r.y);
  }
}

// What the slot of a token's sequence adds to its position.
struct SlotShift {
  const int32_t *token_to_seq, *state_slots, *by_slot;

  __device__ __forceinline__ int32_t of(int32_t tok) const {
    if (by_slot == nullptr) return 0;
    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t slot = seq >= 0 ? __ldg(state_slots + seq) : -1;
    return slot >= 0 ? __ldg(by_slot + slot) : 0;
  }
};

__global__ __launch_bounds__(128) void rope_angles_kernel(const int32_t* positions, const int32_t* pair_axis,
                                                          const float* inv_freq, float2* out, SlotShift shift,
                                                          int32_t total, int32_t axes, int32_t pairs) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * 128u + threadIdx.x);
  if (i >= total) return;
  const int32_t tok = i / pairs, pair = i % pairs;
  const int32_t axis = pair_axis != nullptr ? __ldg(pair_axis + pair) : 0;
  const int32_t position = __ldg(positions + tok * axes + axis) + shift.of(tok);
  const float angle = static_cast<float>(position) * __ldg(inv_freq + pair);
  // In units of pi and within [-1, 1]: this form of sine and cosine has no slow path that needs a stack.
  const double turns = static_cast<double>(angle) * 0.31830988618379067154;
  float s, c;
  sincospif(static_cast<float>(turns - 2.0 * rint(0.5 * turns)), &s, &c);
  out[i] = make_float2(c, s);
}

// Row of a position in the pages of a sequence, or -1.
__device__ __forceinline__ int32_t paged_row(const int32_t* block_table, int32_t max_blocks, int32_t block_size,
                                             int32_t seq, int32_t pos) {
  if (seq < 0 || pos < 0) return -1;
  const int32_t lb = pos / block_size;
  if (lb >= max_blocks) return -1;
  const int32_t pb = __ldg(block_table + static_cast<int64_t>(seq) * max_blocks + lb);
  return pb >= 0 ? pb * block_size + (pos - lb * block_size) : -1;
}

__device__ __forceinline__ int32_t to_int8(float x, float per_unit) {
  return max(-127, min(127, static_cast<int32_t>(rintf(x * per_unit))));
}

// Orthonormal Walsh-Hadamard transform of 512 values, 16 neighboring ones per lane, but for the factor 1 / sqrt(512).
constexpr float kHadamardUnit = 0.04419417382415922f;

__device__ __forceinline__ void hadamard_512(float (&v)[16], int lane) {
#pragma unroll
  for (int d = 1; d < 16; d <<= 1) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if ((i & d) != 0) continue;
      const float a = v[i], b = v[i + d];
      v[i] = a + b;
      v[i + d] = a - b;
    }
  }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const float sign = (lane & d) != 0 ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = fmaf(sign, v[i], __shfl_xor_sync(0xFFFFFFFFu, v[i], d));
  }
}

struct RowWriteParams {
  const uint4* raw;    // [tokens][72]
  const uint4* norm;   // [64]
  const float2* rope;  // [tokens][32]
  RowBank bank;
  const int32_t *block_table, *state_slots, *token_to_seq, *positions;
  int32_t max_blocks, block_size, slot_base, slot_rows;
  FineRows fine;  // of the pages
  float eps;
  bool opens_group;  // no list names rows of this step yet
  RowTiers tiers;
};

// Step of the 4-bit values in root mean squares of their row, for the smallest error of normal values.
constexpr float kLatentStep = 0.38f;

// One token per CTA, 16 latent values and a rotary pair per lane.
__global__ __launch_bounds__(32) void mla_sparse_row_write_kernel(RowWriteParams p) {
  constexpr uint32_t kAll = 0xFFFFFFFFu;
  const int lane = static_cast<int>(threadIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = __ldg(p.token_to_seq + tok), pos = __ldg(p.positions + tok);
  if (seq < 0 || pos < 0) return;
  // The row for a value in 4 bits or for its coarse half, the row for the fine one, and the copy of a row in CPU RAM.
  const int32_t slot = p.state_slots != nullptr ? __ldg(p.state_slots + seq) : -1;
  int32_t row, fine = -1, copy = -1;
  if (p.block_table == nullptr) {
    if (slot < 0) return;
    row = p.slot_base + 2 * (slot * p.slot_rows + pos % p.slot_rows);
    fine = row + 1;
  } else {
    row = paged_row(p.block_table, p.max_blocks, p.block_size, seq, pos);
    if (row < 0) return;
    if (slot >= 0) fine = p.fine.row(slot, pos);
    const RowTiers& t = p.tiers;
    if (row >= t.card_rows) {
      row += t.to_ram;
      if (t.to_mirror != 0) {
        copy = row + t.to_mirror;
      } else if (t.places != nullptr) {
        if (lane == 0) {
          copy = p.opens_group ? cached_row<Use::kFirstWrite>(t, row, t.state[0])
                               : cached_row<Use::kLaterWrite>(t, row, t.state[1]);
        }
        copy = __shfl_sync(kAll, copy, 0);
        if (copy == row) copy = -1;
      }
    }
  }

  const uint4* const raw = p.raw + static_cast<int64_t>(tok) * ((kLatent + kRotary) / 8);
  const uint4 xa = __ldg(raw + 2 * lane), xb = __ldg(raw + 2 * lane + 1);
  const uint4 wa = __ldg(p.norm + 2 * lane), wb = __ldg(p.norm + 2 * lane + 1);
  const uint32_t x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
  const uint32_t w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
  float v[16], squares = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = half_at(x[i >> 1], i & 1);
    squares += v[i] * v[i];
  }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) squares += __shfl_xor_sync(kAll, squares, d);
  const float factor = kHadamardUnit / sqrtf(squares / static_cast<float>(kLatent) + p.eps);
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] *= half_at(w[i >> 1], i & 1) * factor;
  hadamard_512(v, lane);
  float size = 0.0f, peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    size += v[i] * v[i];
    peak = fmaxf(peak, fabsf(v[i]));
  }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    size += __shfl_xor_sync(kAll, size, d);
    peak = fmaxf(peak, __shfl_xor_sync(kAll, peak, d));
  }
  const bool exact = fine >= 0;
  const float scale = exact ? peak / 127.5f : kLatentStep * sqrtf(size / static_cast<float>(kLatent));
  const float per_unit = scale > 0.0f ? 1.0f / scale : 0.0f;
  const float middle = exact ? 127.5f : 7.5f, most = exact ? 255.0f : 15.0f;
  uint32_t main_words[2] = {0u, 0u}, fine_words[2] = {0u, 0u};
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint32_t u = static_cast<uint32_t>(fminf(fmaxf(rintf(v[i] * per_unit + middle), 0.0f), most));
    const int at = 8 * (i & 3) + (i & 4);
    main_words[i >> 3] |= (exact ? u >> 4 : u) << at;
    fine_words[i >> 3] |= (u & 15u) << at;
  }
  const auto store_latent = [&](int32_t to, const uint32_t(&words)[2]) {
    reinterpret_cast<uint2*>(p.bank.latent + static_cast<int64_t>(to) * 16)[lane] = make_uint2(words[0], words[1]);
  };
  store_latent(row, main_words);

  const uint32_t pair = __ldg(reinterpret_cast<const uint32_t*>(raw + kLatent / 8) + lane);
  const float2 angle = __ldg(p.rope + static_cast<int64_t>(tok) * kPairs + lane);
  const float2 r = rotate(half_at(pair, 0), half_at(pair, 1), angle);
  float top = fmaxf(fabsf(r.x), fabsf(r.y));
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) top = fmaxf(top, __shfl_xor_sync(kAll, top, d));
  const float r_unit = top > 0.0f ? 127.0f / top : 0.0f, r_scale = top / 127.0f;
  const auto store_rotary = [&](int32_t to, float unit) {
    reinterpret_cast<uint16_t*>(p.bank.rotary + static_cast<int64_t>(to) * 4)[lane] = static_cast<uint16_t>(
        static_cast<uint32_t>(to_int8(r.x, unit) + 128) | static_cast<uint32_t>(to_int8(r.y, unit) + 128) << 8);
  };
  store_rotary(row, r_unit);
  if (exact) {
    store_latent(fine, fine_words);
    store_rotary(fine, 0.0f);
  }
  if (copy >= 0) {
    store_latent(copy, main_words);
    store_rotary(copy, r_unit);
  }
  if (lane == 0) {
    const float own = exact ? 16.0f * scale : scale;
    const float2 scales = make_float2(own, own > 0.0f ? r_scale / own : 0.0f);
    p.bank.scales[row] = scales;
    if (exact) p.bank.scales[fine] = make_float2(scale, 0.0f);
    if (copy >= 0) p.bank.scales[copy] = scales;
  }
}

struct IndexPrepParams {
  const uint16_t* k;                 // [tokens][128] FP16
  const float *norm_w, *norm_b;      // [128]
  const uint16_t* weights;           // [tokens][heads] FP16
  const float2* rope;                // [tokens][32]
  const uint32_t* q;                 // [tokens][heads][64] pairs of FP16
  uint8_t* q8;                       // [tokens][heads][128]
  uint8_t* rows;                     // [rows][128]
  float2* scales;
  float* weights_out;                // [tokens][heads]
  const int32_t *block_table, *token_to_seq, *positions;
  int32_t heads, max_blocks, block_size;
  float eps, weights_scale;
};

__device__ __forceinline__ float half_value(uint16_t bits) { return half_at(bits, 0); }

__device__ __forceinline__ uint16_t two_int8(float x, float y, float per_unit) {
  return static_cast<uint16_t>((static_cast<uint32_t>(to_int8(x, per_unit)) & 0xFFu) |
                               (static_cast<uint32_t>(to_int8(y, per_unit)) & 0xFFu) << 8);
}

// One token per CTA. 128 threads: one key value each, and the queries of heads tid / 32, tid / 32 + 4, ...
__global__ __launch_bounds__(128) void rotary_index_prep_kernel(IndexPrepParams p) {
  __shared__ float part[4];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const float2* rope = p.rope + static_cast<int64_t>(tok) * kPairs;
  const float2 cs_lane = __ldg(rope + lane);
  for (int h = warp; h < p.heads; h += 4) {
    // A lane has one pair of the half with positions and one of the half without.
    const int64_t at = static_cast<int64_t>(tok) * p.heads + h;
    const uint32_t a = __ldg(p.q + at * 64 + lane), b = __ldg(p.q + at * 64 + 32 + lane);
    const float2 turned = rotate(half_at(a, 0), half_at(a, 1), cs_lane);
    const float2 plain = make_float2(half_at(b, 0), half_at(b, 1));
    float top = fmaxf(fmaxf(fabsf(turned.x), fabsf(turned.y)), fmaxf(fabsf(plain.x), fabsf(plain.y)));
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, d));
    const float scale = top / 127.0f, per_unit = scale > 0.0f ? 1.0f / scale : 0.0f;
    uint16_t* out = reinterpret_cast<uint16_t*>(p.q8 + at * 128);
    out[lane] = two_int8(turned.x, turned.y, per_unit);
    out[32 + lane] = two_int8(plain.x, plain.y, per_unit);
    if (lane == 0) p.weights_out[at] = half_value(p.weights[at]) * p.weights_scale * scale;
  }
  const int64_t row =
      paged_row(p.block_table, p.max_blocks, p.block_size, __ldg(p.token_to_seq + tok), __ldg(p.positions + tok));
  if (row < 0) return;
  // Sum, then squares around the mean, then the largest value. Every thread adds in the same order.
  float x = half_value(p.k[static_cast<int64_t>(tok) * 128 + tid]);
  const auto over_block = [&](float v, bool largest) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const float o = __shfl_xor_sync(0xFFFFFFFFu, v, d);
      v = largest ? fmaxf(v, o) : v + o;
    }
    if (lane == 0) part[warp] = v;
    __syncthreads();
  };
  over_block(x, false);
  x -= (part[0] + part[1] + part[2] + part[3]) * (1.0f / 128.0f);
  __syncthreads();
  over_block(x * x, false);
  x /= sqrtf((part[0] + part[1] + part[2] + part[3]) * (1.0f / 128.0f) + p.eps);
  __syncthreads();
  x = x * __ldg(p.norm_w + tid) + __ldg(p.norm_b + tid);
  const float other = __shfl_xor_sync(0xFFFFFFFFu, x, 1);
  if (warp < 2) {
    const float2 cs = __ldg(rope + (tid >> 1));
    x = (tid & 1) ? x * cs.x + other * cs.y : x * cs.x - other * cs.y;
  }
  over_block(fabsf(x), true);
  const float scale = fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3])) / 127.0f;
  p.rows[row * 128 + tid] = static_cast<uint8_t>(to_int8(x, scale > 0.0f ? 1.0f / scale : 0.0f) & 0xFF);
  if (tid == 0) p.scales[row] = make_float2(scale, scale);
}

struct GateParams {
  const uint4* base;     // [tokens][hidden / 8] of FP16
  const float4* weight;  // [hidden / 4]
  const float* bias;
  uint4* h;
  int32_t hidden;
  float eps;
};

// One token per CTA, 256 threads, 8 values per thread and round.
__global__ __launch_bounds__(256) void residual_gate_kernel(GateParams p) {
  __shared__ float2 part[8];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, n = p.hidden / 8;
  const int64_t at = static_cast<int64_t>(blockIdx.x) * n;
  float squares = 0.0f, dot = 0.0f;
  for (int i = tid; i < n; i += 256) {
    const uint4 x4 = __ldg(p.base + at + i);
    const float4 lo = __ldg(p.weight + 2 * i), hi = __ldg(p.weight + 2 * i + 1);
    const uint32_t x[4] = {x4.x, x4.y, x4.z, x4.w};
    const float w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float a = half_at(x[j >> 1], j & 1);
      squares += a * a;
      dot += a * w[j];
    }
  }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    squares += __shfl_xor_sync(0xFFFFFFFFu, squares, d);
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
  }
  if (lane == 0) part[warp] = make_float2(squares, dot);
  __syncthreads();
  squares = dot = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    squares += part[w].x;
    dot += part[w].y;
  }
  const float bias = p.bias != nullptr ? __ldg(p.bias) : 0.0f;
  const float logit = dot / sqrtf(squares / static_cast<float>(p.hidden) + p.eps) + bias;
  const float beta = 1.0f / (1.0f + expf(-logit));
  for (int i = tid; i < n; i += 256) {
    const uint4 x4 = __ldg(p.base + at + i), h4 = p.h[at + i];
    const uint32_t x[4] = {x4.x, x4.y, x4.z, x4.w}, h[4] = {h4.x, h4.y, h4.z, h4.w};
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = half_at(x[j], 0), b = half_at(x[j], 1);
      o[j] = half2_bits(a + beta * (half_at(h[j], 0) - a), b + beta * (half_at(h[j], 1) - b));
    }
    p.h[at + i] = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

struct PackParams {
  const float* src;
  uint4* dst;
  float* scales;
  int64_t head_stride, out_stride, in_stride;
  int32_t in_dim, out_dim;
  float factor;
};

// Block: 32 lanes of one piece. Pieces of a head: [out_dim / kTileOut][in_dim / kPieceIn].
__global__ __launch_bounds__(32) void head_linear_pack_kernel(PackParams p) {
  const int lane = static_cast<int>(threadIdx.x), across = p.in_dim / kPieceIn;
  const int32_t pieces = p.out_dim / kTileOut * across, piece = static_cast<int32_t>(blockIdx.x) % pieces;
  const int64_t head = blockIdx.x / static_cast<unsigned>(pieces);
  const int out0 = piece / across * kTileOut, in0 = piece % across * kPieceIn;
  uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    const int2 at = tile_place(lane, i);
    const float* const row = p.src + head * p.head_stride + (out0 + at.x) * p.out_stride;
    float peak = 0.0f;
    for (int in = 0; in < p.in_dim; ++in) peak = fmaxf(peak, fabsf(row[in * p.in_stride]));
    const float per_unit = peak > 0.0f ? 127.0f / peak : 0.0f;
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int value = to_int8(row[(in0 + tile * kTileIn + at.y) * p.in_stride], per_unit);
      w[i >> 1] |= two_places(value, tile) << (16 * (i & 1));
    }
    // Every lane with values of this output writes the same.
    p.scales[head * p.out_dim + out0 + at.x] = peak * (p.factor * kMagnitudesPerOne / 127.0f);
  }
  p.dst[static_cast<int64_t>(blockIdx.x) * 32 + lane] = make_uint4(w[0], w[1], w[2], w[3]);
}

struct HeadLinearParams {
  const uint2* in;      // [tokens][heads][in_dim + rotary] FP16
  const uint4* weight;  // [heads][out_dim / kTileOut][in_dim / kPieceIn][32]
  const float* scales;  // [heads][out_dim]
  const float2* rope;
  __half* out;          // [tokens][heads][out_dim + rotary] FP16
  int32_t tokens, heads, in_dim, out_dim, rotary;
};

constexpr int kLinearWarps = 8;
constexpr int kLinearOut = kLinearWarps * kTileOut;  // outputs per block, or half of it
constexpr int kMaxIn = 512;

// Block (x, y): outputs x % parts of head x / parts, for the 8 * kGroups tokens from 8 * kGroups * y on. A lane has
// kAhead pieces of the weights under way.
template <int kGroups, int kWarps, int kAhead>
__global__ __launch_bounds__(32 * kWarps) void head_linear_kernel(HeadLinearParams p) {
  constexpr int kOut = kWarps * kTileOut;
  extern __shared__ uint4 smem[];
  uint2* const x = reinterpret_cast<uint2*>(smem);  // [group][in_dim * 2] in the order of the B operand
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int parts = p.out_dim / kOut, head = static_cast<int>(blockIdx.x) / parts;
  const int part = static_cast<int>(blockIdx.x) % parts, first = 8 * kGroups * static_cast<int>(blockIdx.y);
  const int in_row = p.in_dim + p.rotary, out_row = p.out_dim + p.rotary, pieces = p.in_dim / kPieceIn;
  const uint4* weight =
      p.weight + ((static_cast<int64_t>(head) * parts + part) * kWarps + warp) * pieces * 32 + lane;
  uint4 next[kAhead];
#pragma unroll
  for (int i = 0; i < kAhead; ++i) next[i] = i < pieces ? __ldg(weight + 32 * i) : make_uint4(0u, 0u, 0u, 0u);
  using Output = LinearOutput<kGroups>;
  const int row0 = part * kOut + warp * kTileOut;
  const float* const own = p.scales + static_cast<int64_t>(head) * p.out_dim + row0 + Output::first_out(lane);
  const float scale[2] = {__ldg(own), __ldg(own + Output::kOutStep)};

  // Element (group, token of the group, 4 values): 4 values go to one place each.
  for (int i = tid; i < kGroups * 8 * (p.in_dim / 4); i += 32 * kWarps) {
    const int in4 = i % (p.in_dim / 4), t = i / (p.in_dim / 4), tok = first + t;
    const uint2 v = tok < p.tokens
                        ? __ldg(p.in + (static_cast<int64_t>(tok) * p.heads + head) * (in_row / 4) + in4)
                        : make_uint2(0u, 0u);
    store_token_piece(x + (t >> 3) * p.in_dim * 2, t & 7, in4, v);
  }
  __syncthreads();

  Output out;
  out.clear();
  for (int base = 0; base < pieces; base += kAhead) {
    uint4 w[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      w[i] = next[i];
      if (base + kAhead + i < pieces) next[i] = __ldg(weight + 32 * (base + kAhead + i));
    }
#pragma unroll
    for (int i = 0; i < kAhead; ++i) {
      if (base + i < pieces) out.add(w[i], x, p.in_dim, base + i, lane);
    }
  }
  out.each([&](int t, int row, float v) {
    if (first + t < p.tokens) {
      p.out[(static_cast<int64_t>(first + t) * p.heads + head) * out_row + row0 + row] = __float2half_rn(v);
    }
  }, lane, scale);
  if (p.rotary != 0 && part == 0) {
    for (int t = warp; t < 8 * kGroups && first + t < p.tokens; t += kWarps) {
      const int64_t at = static_cast<int64_t>(first + t) * p.heads + head;
      rotate_pairs(reinterpret_cast<const uint32_t*>(p.in + at * (in_row / 4) + p.in_dim / 4),
                   reinterpret_cast<uint32_t*>(p.out + at * out_row + p.out_dim),
                   p.rope + static_cast<int64_t>(first + t) * kPairs, lane, kPairs);
    }
  }
}

}  // namespace onecat::mla_sparse
