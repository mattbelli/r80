// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — SM80 output head that returns only the best rows per token.
//   1. Scan: a 4-bit copy of an SM8-G128 matrix scores every row.
//   2. Refine: the best 32 rows are re-scored from the SM8 planes, so the scores
//      equal a full pass over those planes at about a quarter of the memory.
// Draft steps can scan a small 4-bit copy of selected words instead and keep the
// 4-bit scores: a draft only has to be a good guess, the full head checks it.
// All sums run in a fixed order. No host sync; safe inside CUDA graphs.
//
// 4-bit plane: uint4 q[k/32][n] with the tile, lane and word order of SM8. One
// word holds eight weights of one row; pair p is inputs {2c, 2c+1} + 8p at bits
// 4p and 16+4p (three magnitude bits each). Signs sit where rotating right by 4p
// brings them to bits 15 and 31, so one mask leaves two raw FP16 values.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/select_best.cuh"
#include "../common/sm70_common.cuh"
#include "sm8_common.cuh"

#include "onecat/ops_gemm.h"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace onecat::sm8 {
namespace {

namespace sel = onecat::select;

constexpr int kCand = 32;         // rows re-scored per token
constexpr int kBatchRows = 64;    // tokens per launch pair
constexpr int kMaxRows = 1 << 18; // sixteen tile maxima per thread
constexpr int kMaxParts = 64;     // inputs / 128: up to 8,192 inputs

// Tile maxima per token in the workspace, padded so that every row is aligned.
__host__ __device__ __forceinline__ int tile_stride(int n) {
  return ((n >> 6) + 7) & ~7;
}

__device__ __forceinline__ uint32_t scan_pair(uint32_t q, int p) {
  return (p == 0 ? q : __funnelshift_r(q, q, 4 * p)) & 0x80078007u;
}

// ---------------------------------------------------------------------------
// One-shot packer: SM8 planes -> 4 bits with the best of a few clip points.
// ---------------------------------------------------------------------------

struct PackArgs {
  const uint4* w[2];
  const uint4* s[2];
  uint4* out_w;
  half* out_s;
  int planes, n;
};

__global__ __launch_bounds__(64) void lm_head_sm8_scan_pack_kernel(
    const PackArgs p) {
  const int group = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(threadIdx.x);
  const int g = col & 7;
  const int word = 2 * (col >> 4) + ((col >> 3) & 1);
  float unit[2] = {0.0f, 0.0f};
#pragma unroll
  for (int q = 0; q < 2; ++q)
    if (q < p.planes)
      unit[q] = kSm8Unit *
                __half2float(reinterpret_cast<const half*>(
                    p.s[q] + static_cast<int64_t>(group) * (p.n >> 3) +
                    tile * 8 + g)[word]);
  // Inputs {2c, 2c+1, 2c+8, 2c+9} of 16-input block b.
  auto load = [&](int b, int c, float* v) {
    float2 lo{0.0f, 0.0f}, hi{0.0f, 0.0f};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      if (q >= p.planes) continue;
      const uint32_t raw = reinterpret_cast<const uint32_t*>(
          p.w[q] + static_cast<int64_t>(8 * group + b) * p.n + tile * 64 +
          2 * (4 * g + c))[word];
      const uint32_t a = sm8_raw_pair(raw), z = sm8_raw_pair(sm8_rot8(raw));
      const float2 fa = __half22float2(*reinterpret_cast<const half2*>(&a));
      const float2 fz = __half22float2(*reinterpret_cast<const half2*>(&z));
      lo.x += fa.x * unit[q];
      lo.y += fa.y * unit[q];
      hi.x += fz.x * unit[q];
      hi.y += fz.y * unit[q];
    }
    v[0] = lo.x;
    v[1] = lo.y;
    v[2] = hi.x;
    v[3] = hi.y;
  };
  float top = 0.0f;
  for (int i = 0; i < 32; ++i) {
    float v[4];
    load(i >> 2, i & 3, v);
#pragma unroll
    for (int j = 0; j < 4; ++j) top = fmaxf(top, fabsf(v[j]));
  }
  // Least-squares scale for each clip point; keep the one that explains most.
  constexpr int kClips = 6;
  constexpr float kClip[kClips] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f};
  float wq[kClips], qq[kClips];
#pragma unroll
  for (int c = 0; c < kClips; ++c) wq[c] = qq[c] = 0.0f;
  const float inv = top > 0.0f ? 7.0f / top : 0.0f;
  for (int i = 0; i < 32; ++i) {
    float v[4];
    load(i >> 2, i & 3, v);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int c = 0; c < kClips; ++c) {
        const float q = fminf(rintf(fabsf(v[j]) * (inv / kClip[c])), 7.0f);
        wq[c] += fabsf(v[j]) * q;
        qq[c] += q * q;
      }
  }
  float gain = -1.0f, step = 0.0f, scale = 0.0f;
#pragma unroll
  for (int c = 0; c < kClips; ++c) {
    if (qq[c] > 0.0f && wq[c] * wq[c] / qq[c] > gain) {
      gain = wq[c] * wq[c] / qq[c];
      step = inv / kClip[c];
      scale = wq[c] / qq[c];
    }
  }
  p.out_s[(static_cast<int64_t>(group) * (p.n >> 3) + tile * 8 + g) * 8 + word] =
      __float2half_rn(scale);
  for (int i = 0; i < 16; ++i) {  // output word: 32-input block i >> 2, lane i & 3
    uint32_t out = 0u;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float v[4];
      load(2 * (i >> 2) + e, i & 3, v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int at = 4 * (2 * e + (j >> 1)) + 16 * (j & 1);
        const uint32_t q =
            static_cast<uint32_t>(fminf(rintf(fabsf(v[j]) * step), 7.0f));
        out |= q << at;
        if (v[j] < 0.0f) out |= 1u << ((at + 15) & 31);
      }
    }
    reinterpret_cast<uint32_t*>(p.out_w +
                                static_cast<int64_t>(4 * group + (i >> 2)) * p.n +
                                tile * 64 + 2 * (4 * g + (i & 3)))[word] = out;
  }
}

// ---------------------------------------------------------------------------
// Scan: 64 rows x 8*TB tokens per CTA, whole 128-input groups split over warps.
// ---------------------------------------------------------------------------

struct ScanArgs {
  const half* x;
  const uint4* w;
  const uint4* s;
  uint16_t* keys;    // [m][n]
  uint16_t* best;    // [m][n / 64]
  int32_t* arrived;  // [m], cleared here for the refine launch
  int m, n, k, valid;
};

template <int W, int ST, int TB>
struct ScanShape {
  static constexpr int kTok = 8 * TB;
  static constexpr int kOffX = 128;            // 64 rows x 64 inputs x 4 bits
  static constexpr int kOffS = 128 + 64 * TB;  // 64 inputs x 8 tokens per block
  static constexpr int kSlot = kOffS + 8;      // uint4 per ring stage
  static constexpr int kRow = 68;              // floats per reduction row
  static constexpr int kRing = W * ST * kSlot * 16;
  static constexpr int kReduce = W * kTok * kRow * 4;
  static constexpr int kSmem = kRing > kReduce ? kRing : kReduce;
};

template <int W, int ST, int TB>
__global__ __launch_bounds__(W * 32) void lm_head_sm8_scan_kernel(
    const ScanArgs p) {
  using S = ScanShape<W, ST, TB>;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c4 = lane & 3;
  const int tile = static_cast<int>(blockIdx.y);
  const int row0 = static_cast<int>(blockIdx.x) * S::kTok;
  const int m = min(S::kTok, p.m - row0);
  const int groups = p.k >> 7;
  const int first = (warp * groups) / W;
  const int units = 2 * (((warp + 1) * groups) / W - first);  // 64 inputs each

  const uint4* pw = p.w + static_cast<int64_t>(first) * 4 * p.n + tile * 64 + lane;
  const uint2* ps = reinterpret_cast<const uint2*>(
                        p.s + static_cast<int64_t>(first) * (p.n >> 3) + tile * 8) +
                    2 * (lane & 7) + ((lane >> 3) & 1);
  const half* px[TB];
  int xn[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) {
    const bool live = b * 8 + g < m;
    xn[b] = live ? 16 : 0;
    px[b] = p.x + static_cast<int64_t>(row0 + (live ? b * 8 + g : 0)) * p.k +
            first * 128 + c4 * 8;
  }

  // Swizzled so that every 16-byte shared read of a warp covers whole lines.
  uint4* const wring = smem + warp * ST * S::kSlot;
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(wring));
  const uint32_t d_w0 = static_cast<uint32_t>((lane ^ ((lane >> 3) & 1)) * 16);
  const uint32_t d_w1 = d_w0 + 512u;
  const uint32_t d_x =
      static_cast<uint32_t>((S::kOffX + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16);
  const uint32_t d_s =
      static_cast<uint32_t>((S::kOffS + (lane & 7)) * 16 + (lane & 8));
  const int sw = (lane >> 2) & 1;
  const int r_w0 = (2 * lane) ^ sw;
  const int r_w1 = (2 * lane + 1) ^ sw;
  const uint32_t r_x = static_cast<uint32_t>(
      (S::kOffX + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16);

  int issued = 0;
  auto issue = [&](int slot) {
    if (issued < units) {
      const uint32_t dst = ring + static_cast<uint32_t>(slot * S::kSlot * 16);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        sm8_cp16(dst + 1024u * h + d_w0, pw);
        sm8_cp16(dst + 1024u * h + d_w1, pw + 32);
        pw += p.n;
#pragma unroll
        for (int b = 0; b < TB; ++b) {
          sm8_cp16z(dst + d_x + static_cast<uint32_t>(b * 1024 + h * 512), px[b],
                    xn[b]);
          px[b] += 32;
        }
      }
      if (issued & 1) {  // scales travel with the second half of their group
        if (lane < 16) sm8_cp8(dst + d_s, ps);
        ps += p.n >> 2;
      }
      ++issued;
    }
    sm8_cp_commit();
  };
#pragma unroll
  for (int st = 0; st < ST - 1; ++st) issue(st);

  float acc[TB][4][4], tmp[TB][4][4];
#pragma unroll
  for (int b = 0; b < TB; ++b)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[b][jj][v] = tmp[b][jj][v] = 0.0f;

  int st = 0;
  for (int u = 0; u < units; ++u) {
    sm8_cp_wait<ST - 2>();
    __syncwarp();
    issue(st == 0 ? ST - 1 : st - 1);
    const uint4* const stage = wring + st * S::kSlot;
    const uint32_t stage_b = ring + static_cast<uint32_t>(st * S::kSlot * 16);
    st = (st + 1 == ST) ? 0 : (st + 1);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t x[TB][4];
#pragma unroll
      for (int b = 0; b < TB; ++b)
        sm8_ldsm4(stage_b + r_x + static_cast<uint32_t>(b * 1024 + h * 512), x[b]);
      const uint4 w0 = stage[h * 64 + r_w0];
      const uint4 w1 = stage[h * 64 + r_w1];
      const uint32_t wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int e = 0; e < 2; ++e)  // 16-input half of this 32-input block
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const uint32_t a0 = scan_pair(wd[2 * jj], 2 * e);
          const uint32_t a1 = scan_pair(wd[2 * jj + 1], 2 * e);
          const uint32_t a2 = scan_pair(wd[2 * jj], 2 * e + 1);
          const uint32_t a3 = scan_pair(wd[2 * jj + 1], 2 * e + 1);
#pragma unroll
          for (int b = 0; b < TB; ++b)
            sm8_mma_fp16(tmp[b][jj], a0, a1, a2, a3, x[b][2 * e], x[b][2 * e + 1]);
        }
    }
    if (u & 1) {
      const uint4 sv = stage[S::kOffS + g];
      const half2* s2 = reinterpret_cast<const half2*>(&sv);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float2 sf = __half22float2(s2[jj]);
#pragma unroll
        for (int b = 0; b < TB; ++b)
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            acc[b][jj][v] =
                fmaf(tmp[b][jj][v], v < 2 ? sf.x : sf.y, acc[b][jj][v]);
            tmp[b][jj][v] = 0.0f;
          }
      }
    }
  }
  sm8_cp_wait<0>();

  __syncthreads();
  float* const base = reinterpret_cast<float*>(smem);
  float* const mine = base + warp * S::kTok * S::kRow;
#pragma unroll
  for (int b = 0; b < TB; ++b)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int v = 0; v < 4; ++v)
        mine[(b * 8 + 2 * c4 + (v & 1)) * S::kRow + 16 * jj + 8 * (v >> 1) + g] =
            acc[b][jj][v];
  __syncthreads();

  if (tile == 0 && tid < m) p.arrived[row0 + tid] = 0;
  const int col = tile * 64 + 2 * lane;
  for (int row = warp; row < m; row += W) {
    float2 sum = {0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < W; ++w) {
      const float2 v = *reinterpret_cast<const float2*>(
          base + (w * S::kTok + row) * S::kRow + 2 * lane);
      sum.x += v.x;
      sum.y += v.y;
    }
    const uint32_t k0 =
        col < p.valid ? sel::order_key(__float2half_rn(sum.x * kSm8Unit)) : 0u;
    const uint32_t k1 =
        col + 1 < p.valid ? sel::order_key(__float2half_rn(sum.y * kSm8Unit)) : 0u;
    *reinterpret_cast<uint32_t*>(p.keys + static_cast<int64_t>(row0 + row) * p.n +
                                 col) = k0 | (k1 << 16);
    uint32_t top = max(k0, k1);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1)
      top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, s));
    if (lane == 0)
      p.best[static_cast<int64_t>(row0 + row) * tile_stride(p.n) + tile] =
          static_cast<uint16_t>(top);
  }
}

// ---------------------------------------------------------------------------
// Refine: `span` 128-input groups of one token per CTA. Every CTA finds the same
// candidates; the last one to finish adds all parts in order and ranks them.
// ---------------------------------------------------------------------------

struct RefineArgs {
  const half* x;
  const uint4* w[2];
  const uint4* s[2];
  const uint16_t* keys;
  const uint16_t* best;
  float* partial;  // [m][parts][2 * kCand]
  int32_t* arrived;
  float* out_vals;
  int32_t* out_ids;
  int n, k, planes, span, parts, top_k, id_offset;
};

// The best kCand rows of one token, best first: the tiles with the largest maxima,
// then the rows inside them. entry_index of `top.list[0]` counts within `tile_of`;
// `row_of` holds matrix rows, -1 if fewer rows count. Runs on all 256 threads.
__device__ __forceinline__ void best_rows(const uint16_t* keys, const uint16_t* best,
                                          int n, sel::TopSmem<1>& top, int* tile_of,
                                          int* row_of) {
  const int tid = static_cast<int>(threadIdx.x);
  const int tiles = n >> 6;
  uint32_t e[8];
  sel::unpack_entries(sel::load_eight(best, tid, tiles, true, 0u), tid * 8, e);
  sel::TopList<1> list = sel::best_of_warp<1>(e);
  if (tiles > 8 * sel::kThreads) {
    const int at = sel::kThreads + tid;
    sel::unpack_entries(sel::load_eight(best, at, tiles, true, 0u), at * 8, e);
    sel::keep_best(list, sel::best_of_warp<1>(e));
  }
  sel::best_of_block(list, top);
  if (tid < kCand) tile_of[tid] = sel::entry_index(top.list[0][tid]);
  __syncthreads();

  const int tile = tile_of[tid >> 3];
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  if (tile >= 0)
    v = *reinterpret_cast<const uint4*>(keys + tile * 64 + (tid & 7) * 8);
  sel::unpack_entries(v, tid * 8, e);
  sel::best_of_block(sel::best_of_warp<1>(e), top);
  if (tid < kCand) {
    const int at = sel::entry_index(top.list[0][tid]);
    row_of[tid] = at < 0 ? -1 : tile_of[at >> 6] * 64 + (at & 63);
  }
  __syncthreads();
}

__global__ __launch_bounds__(sel::kThreads) void lm_head_sm8_refine_kernel(
    const RefineArgs p) {
  __shared__ union {
    sel::TopSmem<1> top;
    __align__(16) float parts[kMaxParts][2 * kCand];
  } sm;
  __shared__ int tile_of[kCand];
  __shared__ int row_of[kCand];
  __shared__ float score[kCand];
  __shared__ int last;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int part = static_cast<int>(blockIdx.x);
  const int token = static_cast<int>(blockIdx.y);

  best_rows(p.keys + static_cast<int64_t>(token) * p.n,
            p.best + static_cast<int64_t>(token) * tile_stride(p.n), p.n, sm.top,
            tile_of, row_of);

  // One warp per candidate and plane: lane = 16-input block (3 bits), c (2 bits).
  constexpr int kPer = 2 * kCand / sel::kWarps;
  float total[kPer];
  const uint32_t* word[kPer];
  const half* unit[kPer];
#pragma unroll
  for (int u = 0; u < kPer; ++u) {
    const int id = u * sel::kWarps + warp;
    const int row = id < kCand * p.planes ? row_of[id / p.planes] : -1;
    const bool residual = p.planes == 2 && (id & 1) != 0;
    const uint4* const plane = residual ? p.w[1] : p.w[0];
    const uint4* const scale = residual ? p.s[1] : p.s[0];
    const int w = 2 * ((row >> 4) & 3) + ((row >> 3) & 1);
    total[u] = 0.0f;
    word[u] = nullptr;
    unit[u] = nullptr;
    if (row >= 0) {
      word[u] = reinterpret_cast<const uint32_t*>(
                    plane + static_cast<int64_t>(8 * part * p.span + (lane >> 2)) * p.n +
                    (row & ~63) + 2 * (4 * (row & 7) + (lane & 3))) + w;
      unit[u] = reinterpret_cast<const half*>(
                    scale + static_cast<int64_t>(part * p.span) * (p.n >> 3) +
                    (row >> 6) * 8 + (row & 7)) + w;
    }
  }
  const int g_end = min((part + 1) * p.span, p.k >> 7);
  for (int grp = part * p.span; grp < g_end; ++grp) {
    const half2* const x = reinterpret_cast<const half2*>(
        p.x + static_cast<int64_t>(token) * p.k + grp * 128 + (lane >> 2) * 16 +
        2 * (lane & 3));
    // Every load is in flight before the first value is used.
    const half2 x0 = x[0], x1 = x[4];
    uint32_t raw[kPer];
    half s[kPer];
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      raw[u] = 0u;
      s[u] = __ushort_as_half(0);
      if (word[u] != nullptr) {
        raw[u] = *word[u];
        s[u] = *unit[u];
        word[u] += static_cast<int64_t>(32) * p.n;
        unit[u] += p.n;
      }
    }
    const float2 f0 = __half22float2(x0), f1 = __half22float2(x1);
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const uint32_t a = sm8_raw_pair(raw[u]), z = sm8_raw_pair(sm8_rot8(raw[u]));
      const float2 fa = __half22float2(*reinterpret_cast<const half2*>(&a));
      const float2 fz = __half22float2(*reinterpret_cast<const half2*>(&z));
      float t = fa.x * f0.x + fa.y * f0.y + fz.x * f1.x + fz.y * f1.y;
#pragma unroll
      for (int k = 16; k > 0; k >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, k);
      total[u] = fmaf(t, __half2float(s[u]), total[u]);
    }
  }
  float* const all = p.partial + static_cast<int64_t>(token) * p.parts * (2 * kCand);
#pragma unroll
  for (int u = 0; u < kPer; ++u)
    if (lane == u) all[part * (2 * kCand) + u * sel::kWarps + warp] = total[u];
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    last = atomicAdd(p.arrived + token, 1) == p.parts - 1 ? 1 : 0;
    __threadfence();
  }
  __syncthreads();
  if (last == 0) return;

  // Last one in: add the parts in input order, then rank.
  float4 got[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int at = r * sel::kThreads + tid;  // float4 of the partial table
    if (at < p.parts * (kCand / 2)) {
      const volatile float4* const from = reinterpret_cast<const volatile float4*>(all) + at;
      got[r].x = from->x;
      got[r].y = from->y;
      got[r].z = from->z;
      got[r].w = from->w;
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int at = r * sel::kThreads + tid;
    if (at < p.parts * (kCand / 2)) reinterpret_cast<float4*>(&sm.parts[0][0])[at] = got[r];
  }
  __syncthreads();
  if (tid >= kCand) {
    __syncthreads();
    return;
  }
  const int row = row_of[tid];
  float mine = 0.0f;
  for (int q = 0; q < p.parts; ++q)
    mine += p.planes == 2 ? sm.parts[q][2 * tid] + sm.parts[q][2 * tid + 1]
                          : sm.parts[q][tid];
  mine *= kSm8Unit;
  if (row < 0 || isnan(mine)) mine = -INFINITY;
  score[tid] = mine;
  __syncthreads();
  int rank = 0;  // ties go to the lower row, like a plain argmax
  for (int j = 0; j < kCand; ++j) {
    const uint32_t other = static_cast<uint32_t>(row_of[j]);
    rank += score[j] > mine ||
            (score[j] == mine &&
             (other < static_cast<uint32_t>(row) ||
              (other == static_cast<uint32_t>(row) && j < tid)));
  }
  if (rank < p.top_k) {
    const int64_t at = static_cast<int64_t>(token) * p.top_k + rank;
    p.out_vals[at] = mine;
    p.out_ids[at] = row >= 0 ? row + p.id_offset : -1;
  }
}

// ---------------------------------------------------------------------------
// Short word list: rows moved between 4-bit copies, and a ranking without refine.
// ---------------------------------------------------------------------------

struct SelectArgs {
  const uint16_t* keys;
  const uint16_t* best;
  const int32_t* row_ids;
  float* out_vals;
  int32_t* out_ids;
  int n, top_k;
};

__global__ __launch_bounds__(sel::kThreads) void lm_head_scan_select_kernel(
    const SelectArgs p) {
  __shared__ sel::TopSmem<1> top;
  __shared__ int tile_of[kCand];
  __shared__ int row_of[kCand];
  const int tid = static_cast<int>(threadIdx.x);
  const int token = static_cast<int>(blockIdx.x);
  best_rows(p.keys + static_cast<int64_t>(token) * p.n,
            p.best + static_cast<int64_t>(token) * tile_stride(p.n), p.n, top, tile_of,
            row_of);
  if (tid >= p.top_k) return;
  const int64_t at = static_cast<int64_t>(token) * p.top_k + tid;
  const int id = row_of[tid] >= 0 ? p.row_ids[row_of[tid]] : -1;
  p.out_ids[at] = id;
  p.out_vals[at] =
      id >= 0 ? __half2float(sel::key_to_half(sel::entry_key(top.list[0][tid])))
              : -INFINITY;
}

struct CopyRowsArgs {
  const uint4* src_w;
  const half* src_s;
  uint4* dst_w;
  half* dst_s;
  const int32_t* rows;  // [count][2]: source row, destination row
  int src_n, dst_n, groups;
};

// Place of one matrix row in the 4-bit layout: 16 words and one scale per group.
struct RowPlace {
  int tile, g, word, n;
  __device__ __forceinline__ RowPlace(int row, int n_)
      : tile(row >> 6), g(row & 7), word(2 * ((row >> 4) & 3) + ((row >> 3) & 1)), n(n_) {}
  __device__ __forceinline__ int64_t code(int unit) const {  // unit = 16 * group + i
    return (static_cast<int64_t>(unit >> 2) * n + tile * 64 + 2 * (4 * g + (unit & 3))) *
               4 + word;
  }
  __device__ __forceinline__ int64_t scale(int group) const {
    return (static_cast<int64_t>(group) * (n >> 3) + tile * 8 + g) * 8 + word;
  }
};

__global__ __launch_bounds__(64) void lm_head_scan_copy_rows_kernel(const CopyRowsArgs p) {
  const int tid = static_cast<int>(threadIdx.x);
  const RowPlace from(p.rows[2 * blockIdx.x], p.src_n), to(p.rows[2 * blockIdx.x + 1], p.dst_n);
  const uint32_t* const src = reinterpret_cast<const uint32_t*>(p.src_w);
  uint32_t* const dst = reinterpret_cast<uint32_t*>(p.dst_w);
  for (int unit = tid; unit < 16 * p.groups; unit += 64) dst[to.code(unit)] = src[from.code(unit)];
  for (int group = tid; group < p.groups; group += 64)
    p.dst_s[to.scale(group)] = p.src_s[from.scale(group)];
}

// ---------------------------------------------------------------------------

struct Layout {
  size_t best, partial, arrived, total;
  int span, parts;
  Layout(int rows, int n, int k) {
    auto up = [](size_t v) { return (v + 255u) & ~size_t{255u}; };
    const size_t r = static_cast<size_t>(rows);
    span = rows <= 8 ? 1 : 4;
    parts = ((k >> 7) + span - 1) / span;
    best = up(r * n * 2);
    partial = best + up(r * tile_stride(n) * 2);
    arrived = partial + up(r * parts * 2 * kCand * sizeof(float));
    total = arrived + up(r * sizeof(int32_t));
  }
};

OnecatStatus invalid(const char* what) {
  onecat::detail::set_last_error("onecat_lm_head_sm8_topk: %s", what);
  return ONECAT_ERR_INVALID_ARG;
}

bool good_shape(int n, int k) {
  return n >= 64 * kCand && n % 64 == 0 && n <= kMaxRows && k >= 128 &&
         k % 128 == 0 && k <= 128 * kMaxParts;
}

bool aligned16(const void* p) {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

template <int W, int ST, int TB>
OnecatStatus launch_scan(const ScanArgs& p, int dev, cudaStream_t stream) {
  using S = ScanShape<W, ST, TB>;
  static std::atomic<uint32_t> mask{0u};
  auto kern = lm_head_sm8_scan_kernel<W, ST, TB>;
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (bit == 0u || (mask.load(std::memory_order_relaxed) & bit) == 0u) {
    ONECAT_CUDA_CHECK(cudaFuncSetAttribute(
        kern, cudaFuncAttributeMaxDynamicSharedMemorySize, S::kSmem));
    if (bit != 0u) mask.fetch_or(bit, std::memory_order_relaxed);
  }
  const dim3 grid(static_cast<unsigned int>((p.m + S::kTok - 1) / S::kTok),
                  static_cast<unsigned int>(p.n >> 6));
  kern<<<grid, W * 32, S::kSmem, stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "lm_head_sm8_scan");
}

}  // namespace
}  // namespace onecat::sm8

extern "C" OnecatStatus onecat_lm_head_sm8_scan_pack(
    const void* const* weight, const void* const* scales, int32_t num_planes,
    void* out_weight, void* out_scales, int32_t n, int32_t k,
    OnecatStream stream) {
  using namespace onecat::sm8;
  if (weight == nullptr || scales == nullptr || num_planes < 1 ||
      num_planes > 2 || !aligned16(out_weight) || !aligned16(out_scales) ||
      !good_shape(n, k))
    return invalid("bad arguments for the scan packer");
  PackArgs p{};
  for (int q = 0; q < num_planes; ++q) {
    if (!aligned16(weight[q]) || !aligned16(scales[q]))
      return invalid("SM8 planes must be non-null and 16-byte aligned");
    p.w[q] = static_cast<const uint4*>(weight[q]);
    p.s[q] = static_cast<const uint4*>(scales[q]);
  }
  p.out_w = static_cast<uint4*>(out_weight);
  p.out_s = static_cast<half*>(out_scales);
  p.planes = num_planes;
  p.n = n;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  lm_head_sm8_scan_pack_kernel<<<dim3(static_cast<unsigned int>(k >> 7),
                                      static_cast<unsigned int>(n >> 6)),
                                 64, 0, onecat::detail::unwrap_stream(stream)>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "lm_head_sm8_scan_pack");
}

extern "C" OnecatStatus onecat_lm_head_sm8_topk_workspace_bytes(
    int32_t max_m, int32_t n, int32_t k, size_t* out_bytes) {
  using namespace onecat::sm8;
  if (out_bytes == nullptr || max_m < 1 || !good_shape(n, k))
    return invalid("unsupported workspace shape");
  // Few tokens use more, smaller parts: cover both layouts.
  const int rows = std::min<int>(max_m, kBatchRows);
  *out_bytes = std::max(Layout(rows, n, k).total, Layout(std::min(rows, 8), n, k).total);
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_lm_head_sm8_topk(
    const OnecatLmHeadSm8TopkDesc* desc, OnecatStream stream) {
  using namespace onecat::sm8;
  if (desc == nullptr || desc->m < 0) return invalid("bad descriptor");
  const OnecatLmHeadSm8TopkDesc& d = *desc;
  if (d.m == 0) return ONECAT_OK;
  if (!good_shape(d.n, d.k) || d.top_k < 1 || d.top_k > kCand)
    return invalid("unsupported shape or top_k");
  const int planes = d.weight[1] != nullptr ? 2 : 1;
  if (!aligned16(d.input) || !aligned16(d.scan_weight) ||
      !aligned16(d.scan_scales) || !aligned16(d.weight[0]) ||
      !aligned16(d.scales[0]) || !aligned16(d.workspace) || !d.out_vals ||
      !d.out_ids ||
      (planes == 2 && (!aligned16(d.weight[1]) || !aligned16(d.scales[1]))))
    return invalid("null or misaligned pointer");
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  for (int at = 0; at < d.m; at += kBatchRows) {
    const int m = std::min(kBatchRows, d.m - at);
    const Layout lay(m, d.n, d.k);
    if (d.workspace_bytes < lay.total) return invalid("workspace too small");
    uint8_t* const ws = static_cast<uint8_t*>(d.workspace);
    const half* const x =
        static_cast<const half*>(d.input) + static_cast<int64_t>(at) * d.k;
    uint16_t* const keys = reinterpret_cast<uint16_t*>(ws);
    uint16_t* const best = reinterpret_cast<uint16_t*>(ws + lay.best);
    int32_t* const arrived = reinterpret_cast<int32_t*>(ws + lay.arrived);
    const ScanArgs scan{x,
                        static_cast<const uint4*>(d.scan_weight),
                        static_cast<const uint4*>(d.scan_scales),
                        keys,
                        best,
                        arrived,
                        m,
                        d.n,
                        d.k,
                        d.valid_rows > 0 ? d.valid_rows : d.n};
    const OnecatStatus st = m <= 8 ? launch_scan<4, 4, 1>(scan, dev, cu)
                                   : launch_scan<4, 4, 2>(scan, dev, cu);
    if (st != ONECAT_OK) return st;
    RefineArgs r{};
    r.x = x;
    for (int q = 0; q < planes; ++q) {
      r.w[q] = static_cast<const uint4*>(d.weight[q]);
      r.s[q] = static_cast<const uint4*>(d.scales[q]);
    }
    r.keys = keys;
    r.best = best;
    r.partial = reinterpret_cast<float*>(ws + lay.partial);
    r.arrived = arrived;
    r.out_vals = d.out_vals + static_cast<int64_t>(at) * d.top_k;
    r.out_ids = d.out_ids + static_cast<int64_t>(at) * d.top_k;
    r.n = d.n;
    r.k = d.k;
    r.planes = planes;
    r.span = lay.span;
    r.parts = lay.parts;
    r.top_k = d.top_k;
    r.id_offset = d.id_offset;
    lm_head_sm8_refine_kernel<<<dim3(static_cast<unsigned int>(lay.parts),
                                     static_cast<unsigned int>(m)),
                                onecat::select::kThreads, 0, cu>>>(r);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_lm_head_scan_copy_rows(
    const OnecatLmHeadScanCopyDesc* desc, OnecatStream stream) {
  using namespace onecat::sm8;
  if (desc == nullptr || desc->count < 0) return invalid("bad row copy descriptor");
  const OnecatLmHeadScanCopyDesc& d = *desc;
  if (d.count == 0) return ONECAT_OK;
  if (!aligned16(d.src_weight) || !aligned16(d.src_scales) || !aligned16(d.dst_weight) ||
      !aligned16(d.dst_scales) || d.rows == nullptr || !good_shape(d.dst_n, d.k) ||
      d.src_n < 64 || d.src_n % 64 != 0)
    return invalid("bad arguments for the row copy");
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  const CopyRowsArgs p{static_cast<const uint4*>(d.src_weight),
                       static_cast<const half*>(d.src_scales),
                       static_cast<uint4*>(d.dst_weight),
                       static_cast<half*>(d.dst_scales),
                       d.rows,
                       d.src_n,
                       d.dst_n,
                       d.k >> 7};
  lm_head_scan_copy_rows_kernel<<<static_cast<unsigned int>(d.count), 64, 0,
                                  onecat::detail::unwrap_stream(stream)>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(), "lm_head_scan_copy_rows");
}

extern "C" OnecatStatus onecat_lm_head_scan_topk(const OnecatLmHeadScanTopkDesc* desc,
                                                 OnecatStream stream) {
  using namespace onecat::sm8;
  if (desc == nullptr || desc->m < 0) return invalid("bad scan descriptor");
  const OnecatLmHeadScanTopkDesc& d = *desc;
  if (d.m == 0) return ONECAT_OK;
  if (!good_shape(d.n, d.k) || d.top_k < 1 || d.top_k > kCand || d.m > kBatchRows)
    return invalid("unsupported scan shape or top_k");
  const Layout lay(d.m, d.n, d.k);
  if (!aligned16(d.input) || !aligned16(d.scan_weight) || !aligned16(d.scan_scales) ||
      !aligned16(d.workspace) || !d.row_ids || !d.out_vals || !d.out_ids ||
      d.workspace_bytes < lay.total)
    return invalid("null or misaligned pointer, or workspace too small");
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  uint8_t* const ws = static_cast<uint8_t*>(d.workspace);
  const ScanArgs scan{static_cast<const half*>(d.input),
                      static_cast<const uint4*>(d.scan_weight),
                      static_cast<const uint4*>(d.scan_scales),
                      reinterpret_cast<uint16_t*>(ws),
                      reinterpret_cast<uint16_t*>(ws + lay.best),
                      reinterpret_cast<int32_t*>(ws + lay.arrived),
                      d.m,
                      d.n,
                      d.k,
                      d.n};
  const OnecatStatus st =
      d.m <= 8 ? launch_scan<4, 4, 1>(scan, dev, cu) : launch_scan<4, 4, 2>(scan, dev, cu);
  if (st != ONECAT_OK) return st;
  const SelectArgs pick{scan.keys, scan.best, d.row_ids, d.out_vals, d.out_ids, d.n, d.top_k};
  lm_head_scan_select_kernel<<<static_cast<unsigned int>(d.m), onecat::select::kThreads, 0,
                               cu>>>(pick);
  return onecat::detail::check_cuda(cudaGetLastError(), "lm_head_scan_select");
}
