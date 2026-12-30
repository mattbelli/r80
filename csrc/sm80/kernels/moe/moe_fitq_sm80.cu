// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Ampere SM80 FITQ 1.0 Routed MoE (route, fused Hadamard +
// INT8 operand staging, u8 x s8 IMMA dispatch, and BF16/FP16/FP32 combine).
// Adapted from vllm-ampere-next fitq_moe_core.cu (Apache-2.0), pure C ABI.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"
#include "fitq_codec.cuh"
#include "fitq_common.cuh"
#include "fitq_staging.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace onecat::fitq {
namespace {

constexpr int kRouteThreads = 1024;
constexpr int kCombineWarps = 8;

struct Routing {
  const void* ids;
  const void* expert_map;  // nullptr => identity map
  const int64_t* pointers;
  int64_t global_experts;
  int64_t local_experts;
  int64_t topk;
  bool ids64;
  bool map64;
};

__device__ __forceinline__ int64_t integer_at(const void* ptr, bool wide,
                                              int64_t i) {
  return wide ? static_cast<const int64_t*>(ptr)[i]
              : static_cast<const int32_t*>(ptr)[i];
}

__device__ __forceinline__ int64_t local_expert(const Routing& routing,
                                                int64_t assignment) {
  const int64_t global = integer_at(routing.ids, routing.ids64, assignment);
  if (global < 0 || global >= routing.global_experts) return -1;
  const int64_t local =
      (routing.expert_map != nullptr)
          ? integer_at(routing.expert_map, routing.map64, global)
          : global;
  return (local >= 0 && local < routing.local_experts) ? local : -1;
}

__device__ __forceinline__ const half* expert_part(const Routing& routing,
                                                   int64_t expert,
                                                   int projection, int part) {
  return reinterpret_cast<const half*>(
      routing.pointers[expert * 9 + projection * 3 + part]);
}

template <int kTileRows>
__global__ void __launch_bounds__(kRouteThreads)
    fitq_route_kernel(Routing routing, int64_t assignments, int* table) {
  extern __shared__ int route_shared[];
  const int experts = static_cast<int>(routing.local_experts);
  int* cursor = route_shared;
  int* row_begin = cursor + experts;
  int* tile_begin = row_begin + experts;
  for (int e = static_cast<int>(threadIdx.x); e < experts; e += blockDim.x)
    cursor[e] = 0;
  __syncthreads();

  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int64_t e = local_expert(routing, a);
    if (e >= 0) atomicAdd(&cursor[e], 1);
  }
  __syncthreads();

  const int per = (experts + static_cast<int>(blockDim.x) - 1) /
                  static_cast<int>(blockDim.x);
  const int e0 = min(experts, static_cast<int>(threadIdx.x) * per);
  const int e1 = min(experts, e0 + per);
  int rows = 0;
  int tiles = 0;
  for (int e = e0; e < e1; ++e) {
    rows += cursor[e];
    tiles += (cursor[e] + kTileRows - 1) / kTileRows;
  }
  int row_at, tile_at, row_total, tile_total;
  block_scan2(rows, tiles, row_at, tile_at, row_total, tile_total);
  for (int e = e0; e < e1; ++e) {
    const int count = cursor[e];
    row_begin[e] = row_at;
    tile_begin[e] = tile_at;
    cursor[e] = row_at;
    row_at += count;
    tile_at += (count + kTileRows - 1) / kTileRows;
  }
  if (threadIdx.x == 0) {
    tile_begin[experts] = tile_total;
    table[0] = row_total;
    table[1] = tile_total;
  }
  __syncthreads();

  int4* tile_table =
      reinterpret_cast<int4*>(table + RouteLayout::tiles_offset(assignments));
  for (int t = static_cast<int>(threadIdx.x); t < tile_total; t += blockDim.x) {
    int lo = 0;
    int hi = experts;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (tile_begin[mid] <= t) lo = mid;
      else hi = mid;
    }
    const int first = row_begin[lo] + (t - tile_begin[lo]) * kTileRows;
    const int end = lo + 1 < experts ? row_begin[lo + 1] : row_total;
    tile_table[t] = make_int4(lo, first, min(kTileRows, end - first), 0);
  }

  int* sorted = table + RouteLayout::sorted_offset();
  int* position = table + RouteLayout::position_offset(assignments);
  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int64_t e = local_expert(routing, a);
    int at = -1;
    if (e >= 0) {
      at = atomicAdd(&cursor[e], 1);
      sorted[at] = static_cast<int>(a);
    }
    position[a] = at;
  }
}

// The tables of fitq_route_kernel for at most one assignment per thread, without scans
// over all experts. Experts come in the order of their first assignment.
template <int kTileRows, int kMaxAssignments>
__device__ __forceinline__ void small_route_tables(const Routing& routing,
                                                   int assignments, int* table) {
  __shared__ int expert[kMaxAssignments];
  __shared__ int count[kMaxAssignments];  // rows of an expert at its first assignment
  const int tid = static_cast<int>(threadIdx.x);
  const bool used = tid < assignments;
  const int mine =
      used ? static_cast<int>(local_expert(routing, tid)) : -1;
  if (used) expert[tid] = mine;
  __syncthreads();

  int leader = tid;
  int before = 0;
  int rows = 0;
  if (mine >= 0) {
    for (int a = 0; a < assignments; ++a) {
      if (expert[a] != mine) continue;
      if (rows == 0) leader = a;
      before += a < tid;
      ++rows;
    }
  }
  if (used) count[tid] = leader == tid ? rows : 0;
  __syncthreads();
  if (!used && tid != 0) return;

  int row_at = 0, tile_at = 0, row_total = 0, tile_total = 0;
  for (int a = 0; a < assignments; ++a) {
    const int n = count[a];
    const int tiles = (n + kTileRows - 1) / kTileRows;
    if (a < leader) {
      row_at += n;
      tile_at += tiles;
    }
    row_total += n;
    tile_total += tiles;
  }
  if (tid == 0) {
    table[0] = row_total;
    table[1] = tile_total;
  }
  if (!used) return;
  const int at = mine >= 0 ? row_at + before : -1;
  table[RouteLayout::position_offset(assignments) + tid] = at;
  if (mine < 0) return;
  table[RouteLayout::sorted_offset() + at] = tid;
  if (before % kTileRows == 0) {
    reinterpret_cast<int4*>(table + RouteLayout::tiles_offset(
                                        assignments))[tile_at + before / kTileRows] =
        make_int4(mine, at, min(kTileRows, rows - before), 0);
  }
}

// kFlow: for the one launch of a small step, in its order and with a FlowInputFit behind each row.
template <int kHidden, int kRotIn, bool kBlock, bool kShared, bool kFlow = false, typename InT>
__device__ __forceinline__ void gate_up_operand(
    int64_t block, const InT* x, const Routing& routing, const int* table,
    int64_t num_rows, unsigned char* operand, float* unscale) {
  constexpr int kBlockWarps = kHidden / 512;
  constexpr int kBlocks = kHidden / 128;
  constexpr int64_t kRowBytes = op_row_bytes(kHidden);
  __shared__ float h512_smem[kRotIn == 1024 ? kBlockWarps : 1]
                            [kRotIn == 1024 ? 16 : 1]
                            [kRotIn == 1024 ? 32 : 1];

  const InT* row;
  const half* suh;
  unsigned char* q8;
  float* unscale_dst;
  if constexpr (kShared) {
    const int64_t tok = block;
    if (tok >= num_rows) return;
    suh = expert_part(routing, 0, 0, 1);
    row = x + tok * kHidden;
    q8 = operand + tok * kRowBytes;
    unscale_dst = unscale + tok * 3;
  } else {
    const int64_t task = block;
    if (task >= int64_t(table[0]) * 2) return;
    const int* sorted = table + RouteLayout::sorted_offset();
    const int64_t pos = task >> 1;
    const int projection = static_cast<int>(task & 1);
    const int64_t assignment = sorted[pos];
    suh = expert_part(routing, local_expert(routing, assignment), projection, 1);
    row = x + (assignment / routing.topk) * kHidden;
    q8 = operand + task * kRowBytes;
    unscale_dst = unscale + pos * 3 + projection;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int it = static_cast<int>(threadIdx.x) >> 5;
  const int lane_col = 128 * (lane >> 3) + 8 * (lane & 7);
  const bool vec = aligned16(row) && aligned16(suh);

  float v[16];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = 512 * it + 64 * h + lane_col;
    float xf[8];
    float sf[8];
    load8(row + col, vec, xf);
    load8(suh + col, vec, sf);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[8 * h + j] = __fmul_rn(xf[j], sf[j]);
  }

  hadamard_rot_in_block<kRotIn, kBlockWarps>(v, lane, it, h512_smem);

  if constexpr (kBlock) {
    float bp = lane_peak(v);
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1)
      bp = fmaxf(bp, __shfl_xor_sync(0xffffffffu, bp, d));
    const float amax = fmaxf(bp, 1e-8f);
    const float qs = 127.0f / amax;
    int bsum = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int q[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = i8_quant(v[8 * h + j], qs);
        bsum += q[j];
      }
      store8_i8(q8, 512 * it + 64 * h + lane_col, q);
    }
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1)
      bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if ((lane & 7) == 0) {
      const int blk = 4 * it + (lane >> 3);
      float* meta = reinterpret_cast<float*>(q8 + kHidden);
      meta[blk] = amax / 127.0f;
      meta[kBlocks + blk] = static_cast<float>(bsum);
    }
  } else {
    const float peak = block_peak<kBlockWarps>(lane_peak(v), lane, it);
    const float amax = fmaxf(peak, 1e-8f);
    const float qs = 127.0f / amax;
    int rsum = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int q[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = i8_quant(v[8 * h + j], qs);
        rsum += q[j];
      }
      const int col = 512 * it + 64 * h + lane_col;
      if constexpr (kFlow) {
#pragma unroll
        for (int w = 0; w < 2; ++w)
          *reinterpret_cast<uint32_t*>(q8 + detail::flow_place(col + 4 * w)) = word_of_i8(q + 4 * w);
      } else {
        store8_i8(q8, col, q);
      }
    }
    rsum = block_isum<kBlockWarps>(rsum, lane, it);
    if constexpr (kFlow) {
      if (threadIdx.x == 0)
        *reinterpret_cast<detail::FlowInputFit*>(q8 + kHidden) = {static_cast<float>(rsum), amax / 127.0f};
    } else if (threadIdx.x == 0) {
      *reinterpret_cast<float*>(q8 + kHidden) = static_cast<float>(rsum);
      *unscale_dst = amax / 127.0f;
    }
  }
}

template <int kHidden, int kRotIn, bool kBlock, bool kShared, typename InT>
__global__ void __launch_bounds__(operand_threads(kHidden))
    fitq_gate_up_operand_kernel(const InT* x, Routing routing, const int* table,
                                int64_t num_rows, unsigned char* operand,
                                float* unscale) {
  gate_up_operand<kHidden, kRotIn, kBlock, kShared>(blockIdx.x, x, routing, table,
                                           num_rows, operand, unscale);
}

// Small decode steps with one gate/up operand per token: block 0 writes the route
// tables while the other blocks prepare the operands, which need no table.
template <int kHidden, int kRotIn, typename InT>
__global__ void __launch_bounds__(operand_threads(kHidden))
    fitq_route_operand_kernel(const InT* x, Routing routing, int* table,
                              int assignments, int64_t num_rows,
                              unsigned char* operand, float* unscale) {
  if (blockIdx.x == 0) {
    small_route_tables<kDecodeTileRows, operand_threads(kHidden)>(routing, assignments, table);
  } else {
    gate_up_operand<kHidden, kRotIn, false, true>(
        int64_t(blockIdx.x) - 1, x, routing, table, num_rows, operand, unscale);
  }
}

// The tables of a small step in one launch: the position of each assignment, and the tiles in the
// order of the experts, which is that of their weights in memory.
template <int kHidden>
__device__ __forceinline__ void flow_tables(const Routing& routing, int assignments, int* position,
                                            const detail::FlowParams& f) {
  constexpr int kThreads = operand_threads(kHidden), kMine = 2, kRows = kDecodeTileRows;
  constexpr int kMax = static_cast<int>(kSmallStepTokens) * served_top_k(kHidden);
  static_assert(kMax <= kMine * kThreads);
  extern __shared__ int flow_shared[];
  __shared__ uint64_t tokens[kMax];  // of the rows of a tile, a byte each
  const int tid = static_cast<int>(threadIdx.x), experts = static_cast<int>(routing.local_experts);
  int* const count = flow_shared;  // rows of an expert, and above 16 bits those with a position
  int* const row_at = count + experts;
  int* const tile_at = row_at + experts;
  for (int e = tid; e < experts; e += kThreads) count[e] = 0;
  __syncthreads();
  int mine[kMine];  // the experts of assignments tid and tid + kThreads
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int a = tid + i * kThreads;
    mine[i] = -1;
    if (a >= assignments) continue;
    mine[i] = static_cast<int>(local_expert(routing, a));
    f.opened[a] = detail::FlowOpened{};
    if (mine[i] >= 0) atomicAdd(&count[mine[i]], 1);
  }
  __syncthreads();

  const int per = (experts + kThreads - 1) / kThreads;
  const int e0 = min(experts, tid * per), e1 = min(experts, e0 + per);
  int rows = 0, tiles = 0;
  for (int e = e0; e < e1; ++e) {
    rows += count[e];
    tiles += (count[e] + kRows - 1) / kRows;
  }
  int row, tile, row_total, tile_total;
  block_scan2(rows, tiles, row, tile, row_total, tile_total);
  for (int e = e0; e < e1; ++e) {
    row_at[e] = row;
    tile_at[e] = tile;
    row += count[e];
    tile += (count[e] + kRows - 1) / kRows;
  }
  if (tid == 0) f.header[0] = tile_total, f.header[1] = 0;
  __syncthreads();

#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    const int a = tid + i * kThreads, e = mine[i];
    if (a >= assignments) continue;
    int at = -1;
    if (e >= 0) {
      const int n = atomicAdd(&count[e], 1 << 16) >> 16;
      auto* const bytes = reinterpret_cast<unsigned char*>(tokens + tile_at[e] + n / kRows);
      bytes[n % kRows] = static_cast<unsigned char>(a / routing.topk);
      at = row_at[e] + n;
    }
    position[a] = at;
  }
  __syncthreads();
  for (int e = e0; e < e1; ++e) {
    const int n = count[e] & 0xFFFF;
    if (n == 0) continue;
    const int64_t gate = routing.pointers[int64_t(e) * 9], up = routing.pointers[int64_t(e) * 9 + 3];
    for (int k = 0; k * kRows < n; ++k)
      f.tiles[tile_at[e] + k] = detail::FlowTile{e, row_at[e] + k * kRows, min(kRows, n - k * kRows), 0, gate, up, tokens[tile_at[e] + k], 0};
  }
}

// Block 0 writes the tables while the others prepare the inputs of gate and up, one token each.
template <int kHidden, int kRotIn, typename InT>
__global__ void __launch_bounds__(operand_threads(kHidden))
    fitq_flow_open_kernel(const InT* x, Routing routing, int* position, int assignments, int64_t num_rows,
                          detail::FlowParams f) {
  if (blockIdx.x == 0) {
    flow_tables<kHidden>(routing, assignments, position, f);
  } else {
    gate_up_operand<kHidden, kRotIn, false, true, true>(int64_t(blockIdx.x) - 1, x, routing, nullptr, num_rows, f.in, nullptr);
  }
}

template <int kIntermediate, bool kBlock>
__global__ void __launch_bounds__(32 * (kIntermediate / 128))
    fitq_down_operand_kernel(Routing routing, const int* table,
                             const float* gate_up, unsigned char* operand,
                             float* unscale, float swiglu_limit) {
  constexpr int kBlocks = kIntermediate / 128;
  constexpr int64_t kRowBytes = op_row_bytes(kIntermediate);
  const int64_t pos = blockIdx.x;
  if (pos >= table[0]) return;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int b = static_cast<int>(threadIdx.x) >> 5;
  const int* sorted = table + RouteLayout::sorted_offset();
  const int64_t expert = local_expert(routing, sorted[pos]);
  const half* gate_svh = expert_part(routing, expert, 0, 2);
  const half* up_svh = expert_part(routing, expert, 1, 2);
  const half* down_suh = expert_part(routing, expert, 2, 1);
  const float* gate = gate_up + pos * 2 * kIntermediate;
  const float* up = gate + kIntermediate;

  float g[4];
  float u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = 128 * b + lane + 32 * i;
    g[i] = gate[col];
    u[i] = up[col];
  }
  hadamard128_warp(g, lane);
  hadamard128_warp(u, lane);

  // A narrower expert has nothing in the last blocks.
  const bool here = b < kBlocks - missing_blocks(routing.pointers[expert * 9]);
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = 128 * b + lane + 32 * i;
    v[i] = here ? swiglu_down_input(g[i], u[i], svh_out_sign(gate_svh[col]),
                                    svh_out_sign(up_svh[col]),
                                    __half2float(down_suh[col]), swiglu_limit)
                : 0.0f;
  }
  hadamard128_warp(v, lane);
  unsigned char* q8 = operand + pos * kRowBytes;

  if constexpr (kBlock) {
    float bp = lane_peak(v);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
      bp = fmaxf(bp, __shfl_xor_sync(0xffffffffu, bp, d));
    const float amax = fmaxf(bp, 1e-8f);
    const float qs = 127.0f / amax;
    int bsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = i8_quant(v[i], qs);
      bsum += q;
      q8[128 * b + lane + 32 * i] = uint8_t(int8_t(q));
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
      bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) {
      float* meta = reinterpret_cast<float*>(q8 + kIntermediate);
      meta[b] = amax / 127.0f;
      meta[kBlocks + b] = static_cast<float>(bsum);
    }
  } else {
    const float peak = block_peak<kBlocks>(lane_peak(v), lane, b);
    const float amax = fmaxf(peak, 1e-8f);
    const float qs = 127.0f / amax;
    int rsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = i8_quant(v[i], qs);
      rsum += q;
      q8[128 * b + lane + 32 * i] = uint8_t(int8_t(q));
    }
    rsum = block_isum<kBlocks>(rsum, lane, b);
    if (threadIdx.x == 0) {
      *reinterpret_cast<float*>(q8 + kIntermediate) = static_cast<float>(rsum);
      unscale[pos * 3 + 2] = amax / 127.0f;
    }
  }
}

__device__ __forceinline__ void load4(const float* at, float (&v)[4]) {
  const float4 x = *reinterpret_cast<const float4*>(at);
  v[0] = x.x, v[1] = x.y, v[2] = x.z, v[3] = x.w;
}

__device__ __forceinline__ void load4(const half* at, half (&v)[4]) {
  const ushort4 x = __ldg(reinterpret_cast<const ushort4*>(at));
  v[0] = __ushort_as_half(x.x), v[1] = __ushort_as_half(x.y);
  v[2] = __ushort_as_half(x.z), v[3] = __ushort_as_half(x.w);
}

// The operands of down for results in words. A lane takes four neighbouring values, which is the
// same to the transforms because they treat all bits of an index alike.
template <int kIntermediate>
__global__ void __launch_bounds__(32 * (kIntermediate / 128))
    fitq_down_operand_words_kernel(Routing routing, const int* table, const float* gate_up,
                                   unsigned char* operand, float* unscale, float swiglu_limit) {
  constexpr int kBlocks = kIntermediate / 128;
  const int64_t pos = blockIdx.x;
  if (pos >= table[0]) return;
  const int lane = static_cast<int>(threadIdx.x) & 31, b = static_cast<int>(threadIdx.x) >> 5;
  const int from = 128 * b + 4 * lane;
  const int64_t expert = local_expert(routing, table[RouteLayout::sorted_offset() + pos]);
  const float* const gate = gate_up + pos * 2 * kIntermediate + from;

  float g[4], u[4], v[4];
  load4(gate, g);
  load4(gate + kIntermediate, u);
  hadamard128_warp(g, lane);
  hadamard128_warp(u, lane);
  half gate_svh[4], up_svh[4], down_suh[4];
  load4(expert_part(routing, expert, 0, 2) + from, gate_svh);
  load4(expert_part(routing, expert, 1, 2) + from, up_svh);
  load4(expert_part(routing, expert, 2, 1) + from, down_suh);
  // A narrower expert has nothing in the last blocks.
  const bool here = b < kBlocks - missing_blocks(routing.pointers[expert * 9]);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = here ? swiglu_down_input(g[i], u[i], svh_out_sign(gate_svh[i]), svh_out_sign(up_svh[i]),
                                    __half2float(down_suh[i]), swiglu_limit)
                : 0.0f;
  hadamard128_warp(v, lane);

  const float amax = fmaxf(block_peak<kBlocks>(lane_peak(v), lane, b), 1e-8f);
  const float qs = 127.0f / amax;
  int sum = 0, size = 0;
  uint32_t word = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = i8_quant(v[i], qs);
    sum += q;
    size += abs(q);
    word |= static_cast<uint32_t>(q & 255) << (8 * i);
  }
  unsigned char* const row = operand + pos * op_row_bytes(kIntermediate);
  *reinterpret_cast<uint32_t*>(row + from) = word;

  // One addition over the block for both: 18 bits for the sum of up to 768 values within +-127, 14
  // bits for the sum of their sizes in eighths, at most 12,288.
  static_assert(kIntermediate <= 768);
  const auto both = static_cast<uint32_t>(block_isum<kBlocks>((((size + 7) >> 3) << 18) + sum, lane, b));
  if (threadIdx.x != 0) return;
  sum = static_cast<int>(both << 14) >> 14;
  size = static_cast<int>((both - static_cast<uint32_t>(sum)) >> 18) * 8;
  // No result is larger than span / 2 * size, so with this factor all of them fit 32 bits.
  const int span = weight_span(tagged_code(routing.pointers[expert * 9 + 6]));
  const auto factor = static_cast<uint32_t>(4294700000.0f / static_cast<float>(max(span * size, 2)));
  const auto centre = static_cast<uint32_t>((static_cast<int64_t>(factor) * span * sum) >> 1);
  *reinterpret_cast<float*>(row + kIntermediate) = static_cast<float>(sum);
  *reinterpret_cast<uint2*>(row + word_fit_offset(kIntermediate)) = make_uint2(factor, 32768u - centre);
  unscale[pos * 3 + 2] = amax / 127.0f * (65536.0f / static_cast<float>(factor));
}

template <int kHidden, int OutMode>
__global__ void __launch_bounds__(32 * served_top_k(kHidden))
    fitq_combine_route_kernel(const float* down, const float* weights,
                              Routing routing, const int* table,
                              int64_t assignments, int64_t rows, const float* addend, void* out) {
  constexpr int kTopK = served_top_k(kHidden);
  constexpr int kBlocks = kHidden / 128;
  __shared__ float value[kTopK][4][32];
  __shared__ float wts[kTopK];
  __shared__ int alive[kTopK];
  const int64_t task = blockIdx.x;
  if (task >= rows * kBlocks) return;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int route_idx = static_cast<int>(threadIdx.x) >> 5;
  const int64_t row = task / kBlocks;
  const int base = static_cast<int>(task % kBlocks) * 128 + lane;
  const int* position = table + RouteLayout::position_offset(assignments);
  const int64_t assignment = row * kTopK + route_idx;
  const int pos = position[assignment];
  const bool live = pos >= 0;

  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (live) {
    const half* svh =
        expert_part(routing, local_expert(routing, assignment), 2, 2);
    const float* src = down + int64_t(pos) * kHidden + base;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = src[32 * i];
      sc[i] = svh_out_sign(svh[base + 32 * i]);
    }
  }
  hadamard128_warp(v, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    value[route_idx][i][lane] = __fmul_rn(v[i], sc[i]);
  if (lane == 0) {
    alive[route_idx] = live ? 1 : 0;
    wts[route_idx] = live ? weights[assignment] : 0.0f;
  }
  __syncthreads();
  if (route_idx != 0) return;

  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < kTopK; ++r) {
    if (alive[r]) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        sum[i] = __fmaf_rn(value[r][i][lane], wts[r], sum[i]);
    }
  }
  const int64_t dst_base = row * kHidden + base;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (addend != nullptr) sum[i] = as_stored<OutMode>(sum[i]) + addend[dst_base + 32 * i];
    store1_out<OutMode>(out, dst_base + 32 * i, sum[i]);
  }
}

// Decode combine when all experts share the same down svh output signs:
// sum weighted down outputs first, then run a single H128 and apply the shared sign once.
// 1 warp per 128-col block (32 threads/CTA, 0B SMEM, 0 __syncthreads).
template <int kHidden, int OutMode>
__global__ void __launch_bounds__(32)
    fitq_combine_shared_signs_kernel(const float* down, const float* weights,
                                     Routing routing, const int* table,
                                     int64_t assignments, int64_t rows,
                                     const float* addend, void* out) {
  constexpr int kTopK = served_top_k(kHidden);
  constexpr int kBlocks = kHidden / 128;
  const int64_t task = blockIdx.x;
  if (task >= rows * kBlocks) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int64_t row = task / kBlocks;
  const int col = static_cast<int>(task % kBlocks) * 128 + 4 * lane;
  const int* const position = table + RouteLayout::position_offset(assignments);

  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  bool any = false;
#pragma unroll
  for (int r = 0; r < kTopK; ++r) {
    const int64_t assignment = row * kTopK + r;
    const int pos = __ldg(position + assignment);
    if (pos < 0) continue;
    any = true;
    const float w = __ldg(weights + assignment);
    const float4 d = *reinterpret_cast<const float4*>(down + int64_t(pos) * kHidden + col);
    sum[0] = __fmaf_rn(d.x, w, sum[0]);
    sum[1] = __fmaf_rn(d.y, w, sum[1]);
    sum[2] = __fmaf_rn(d.z, w, sum[2]);
    sum[3] = __fmaf_rn(d.w, w, sum[3]);
  }

  if (any) {
    hadamard128_warp(sum, lane);
    const half* const svh = expert_part(routing, 0, 2, 2) + col;
    half svh4[4];
    load4(svh, svh4);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      sum[i] = __fmul_rn(sum[i], svh_out_sign(svh4[i]));
  }

  const int64_t dst_off = row * kHidden + col;
  if (addend != nullptr) {
    float add4[4];
    if (aligned16(addend)) {
      load4(addend + dst_off, add4);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) add4[i] = addend[dst_off + i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
      sum[i] = as_stored<OutMode>(sum[i]) + add4[i];
  }

  if constexpr (OutMode == 2) {
    if (aligned16(out)) {
      *reinterpret_cast<float4*>(static_cast<float*>(out) + dst_off) =
          make_float4(sum[0], sum[1], sum[2], sum[3]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) store1_out<OutMode>(out, dst_off + i, sum[i]);
    }
  } else if constexpr (OutMode == 1) {
    if ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u) {
      const half2 p0 = __floats2half2_rn(sum[0], sum[1]);
      const half2 p1 = __floats2half2_rn(sum[2], sum[3]);
      *reinterpret_cast<uint2*>(static_cast<half*>(out) + dst_off) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                     *reinterpret_cast<const uint32_t*>(&p1));
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) store1_out<OutMode>(out, dst_off + i, sum[i]);
    }
  } else {
    if ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u) {
      const uint32_t w0 =
          uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(sum[0]))) |
          (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(sum[1]))) << 16);
      const uint32_t w1 =
          uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(sum[2]))) |
          (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(sum[3]))) << 16);
      *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + dst_off) =
          make_uint2(w0, w1);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) store1_out<OutMode>(out, dst_off + i, sum[i]);
    }
  }
}

template <int kHidden, int OutMode>
__global__ void __launch_bounds__(32 * kCombineWarps)
    fitq_combine_fp64_kernel(const float* down, const float* weights,
                             Routing routing, const int* table,
                             int64_t assignments, int64_t rows, void* out) {
  constexpr int kSpans = kHidden / 512;
  const int64_t task =
      int64_t(blockIdx.x) * kCombineWarps + (threadIdx.x >> 5);
  if (task >= rows * kSpans) return;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int lane_col = 128 * (lane >> 3) + 8 * (lane & 7);
  const int* position = table + RouteLayout::position_offset(assignments);
  const bool out_vec = aligned16(out);
  const int64_t row = task / kSpans;
  const int base = static_cast<int>(task % kSpans) * 512 + lane_col;

  double sum[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) sum[i] = 0.0;
  for (int64_t r = 0; r < routing.topk; ++r) {
    const int64_t assignment = row * routing.topk + r;
    const int pos = position[assignment];
    if (pos < 0) continue;
    const half* svh =
        expert_part(routing, local_expert(routing, assignment), 2, 2);
    const bool vec = aligned16(svh);
    const double weight = weights[assignment];
    const float* src = down + int64_t(pos) * kHidden + base;
    float v[16];
    load8(src, v);
    load8(src + 64, v + 8);
    hadamard128_group(v, lane);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float s[8];
      load8(svh + base + 64 * h, vec, s);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float value = __fmul_rn(v[8 * h + j], svh_out_sign_f(s[j]));
        sum[8 * h + j] = fma(static_cast<double>(value), weight, sum[8 * h + j]);
      }
    }
  }
  float rounded[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) rounded[i] = __double2float_rn(sum[i]);
  const int64_t dst_off = row * kHidden + base;
  store8_out<OutMode>(out, dst_off, out_vec, rounded);
  store8_out<OutMode>(out, dst_off + 64, out_vec, rounded + 8);
}

struct WordResults {
  const unsigned char* words;  // [assignment][hidden] int16, in the order of store_words
  const float* unscale;
  float unit;
};

// Where value i of a lane lies in the 128 outputs of a transform. Values i and i + 4 are neighbours.
__host__ __device__ constexpr int word_place(int i) {
  return 64 * (i >> 3) + ((i >> 2) & 1) + 16 * ((i >> 1) & 1) + 8 * (i & 1);
}

// The sum over the experts of a token from results in words. A warp takes 512 outputs. kOneTurn: the
// experts have the same output signs, so their results are added first and rotated back once.
template <int kHidden, int OutMode, bool kOneTurn>
__global__ void __launch_bounds__(32 * kCombineWarps)
    fitq_combine_words_kernel(WordResults down, const float* weights, Routing routing,
                              const int* table, int64_t assignments, int64_t rows, void* out) {
  constexpr int kSpans = kHidden / 512, kTopK = served_top_k(kHidden);
  const int64_t task = int64_t(blockIdx.x) * kCombineWarps + (threadIdx.x >> 5);
  if (task >= rows * kSpans) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int* const position = table + RouteLayout::position_offset(assignments);
  const int64_t row = task / kSpans;
  const int block = static_cast<int>(task % kSpans) * 512 + 128 * (lane >> 3) + 32 * ((lane >> 2) & 1);
  const int base = block + 2 * (lane & 3);       // the lane's first output
  const int from = 2 * block + 16 * (lane & 3);  // and the byte of its word

  float sum[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) sum[i] = 0.0f;
  const half* signs = nullptr;
  for (int r = 0; r < kTopK; ++r) {
    const int64_t assignment = row * kTopK + r;
    const int pos = position[assignment];
    if (pos < 0) continue;
    const half* const svh = expert_part(routing, local_expert(routing, assignment), 2, 2) + base;
    signs = svh;
    const float factor = weights[assignment] * down.unscale[int64_t(pos) * 3 + 2] * down.unit;
    const unsigned char* const src = down.words + int64_t(pos) * kHidden * 2 + from;
    float v[16], turn[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 w4 = *reinterpret_cast<const uint4*>(src + 128 * h);
      const uint32_t w[4] = {w4.x ^ 0x80008000u, w4.y ^ 0x80008000u, w4.z ^ 0x80008000u, w4.w ^ 0x80008000u};
#pragma unroll
      for (int k = 0; k < 8; ++k)  // the word plus 2^15 behind the exponent of 2^23
        v[8 * h + k] = __uint_as_float(__byte_perm(w[k >> 1], 0x4B004B00u, (k & 1) ? 0x5432 : 0x5410)) - 8421376.0f;
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int i = n + (n & 4);
      const float2 s = __half22float2(*reinterpret_cast<const half2*>(svh + word_place(i)));
      if constexpr (kOneTurn) {
        sum[i] = fmaf(v[i], fabsf(s.x) * factor, sum[i]);
        sum[i + 4] = fmaf(v[i + 4], fabsf(s.y) * factor, sum[i + 4]);
      } else {
        v[i] *= fabsf(s.x);
        v[i + 4] *= fabsf(s.y);
        turn[i] = factor * svh_out_sign_f(s.x);
        turn[i + 4] = factor * svh_out_sign_f(s.y);
      }
    }
    if constexpr (!kOneTurn) {
      hadamard128_group_unscaled(v, lane);
#pragma unroll
      for (int i = 0; i < 16; ++i) sum[i] = fmaf(v[i], turn[i], sum[i]);
    }
  }
  if constexpr (kOneTurn) hadamard128_group_unscaled(sum, lane);
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int i = n + (n & 4), at = word_place(i);
    float2 s = make_float2(1.0f, 1.0f);
    if (kOneTurn && signs != nullptr) s = __half22float2(*reinterpret_cast<const half2*>(signs + at));
    constexpr float kScale = hadamard_scale<128>();
    store1_out<OutMode>(out, row * kHidden + base + at, sum[i] * copysignf(kScale, s.x));
    store1_out<OutMode>(out, row * kHidden + base + at + 1, sum[i + 4] * copysignf(kScale, s.y));
  }
}

template <int kHidden, bool kBlock, bool kShared, typename InT>
OnecatStatus launch_gate_up_operand_typed(int rot_in, const InT* x,
                                          const Routing& routing,
                                          const int* table, int64_t rows,
                                          unsigned char* operand,
                                          float* unscale, int64_t assignments,
                                          cudaStream_t stream) {
  const int64_t tasks = kShared ? rows : (2 * assignments);
  if (tasks > std::numeric_limits<int>::max()) {
    onecat::detail::set_last_error("onecat_moe_fitq_forward: operand grid overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  const unsigned int grid = static_cast<unsigned int>(tasks);
  constexpr unsigned int block = operand_threads(kHidden);
  switch (rot_in) {
    case 128:
      fitq_gate_up_operand_kernel<kHidden, 128, kBlock, kShared, InT>
          <<<grid, block, 0, stream>>>(x, routing, table, rows, operand,
                                       unscale);
      break;
    case 256:
      fitq_gate_up_operand_kernel<kHidden, 256, kBlock, kShared, InT>
          <<<grid, block, 0, stream>>>(x, routing, table, rows, operand,
                                       unscale);
      break;
    case 512:
      fitq_gate_up_operand_kernel<kHidden, 512, kBlock, kShared, InT>
          <<<grid, block, 0, stream>>>(x, routing, table, rows, operand,
                                       unscale);
      break;
    case 1024:
      fitq_gate_up_operand_kernel<kHidden, 1024, kBlock, kShared, InT>
          <<<grid, block, 0, stream>>>(x, routing, table, rows, operand,
                                       unscale);
      break;
    default:
      onecat::detail::set_last_error(
          "onecat_moe_fitq_forward: unsupported rot_in_gu=%d", rot_in);
      return ONECAT_ERR_INVALID_ARG;
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_moe_fitq_forward(gate_up_op)");
}

template <int kHidden, typename InT>
OnecatStatus launch_route_operand(int rot_in, const InT* x,
                                  const Routing& routing, int* table,
                                  int assignments, int64_t rows,
                                  unsigned char* operand, float* unscale,
                                  cudaStream_t stream) {
  const auto kern = rot_in == 128   ? fitq_route_operand_kernel<kHidden, 128, InT>
                    : rot_in == 256 ? fitq_route_operand_kernel<kHidden, 256, InT>
                    : rot_in == 512 ? fitq_route_operand_kernel<kHidden, 512, InT>
                                    : fitq_route_operand_kernel<kHidden, 1024, InT>;
  kern<<<static_cast<unsigned int>(rows + 1), operand_threads(kHidden), 0, stream>>>(
      x, routing, table, assignments, rows, operand, unscale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_moe_fitq_forward(route + operand)");
}

OnecatStatus launch_down_operand(int intermediate, const Routing& routing,
                                 const int* table, const float* gate_up,
                                 unsigned char* operand, float* unscale,
                                 int64_t assignments, float swiglu_limit,
                                 bool is_block, bool words,
                                 cudaStream_t stream) {
  if (assignments > std::numeric_limits<int>::max()) {
    onecat::detail::set_last_error("onecat_moe_fitq_forward: down_op grid overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  const unsigned int grid = static_cast<unsigned int>(assignments);
  with_intermediate(intermediate, [&](auto n) {
    constexpr int kIntermediate = decltype(n)::value;
    const auto kernel = words      ? fitq_down_operand_words_kernel<kIntermediate>
                        : is_block ? fitq_down_operand_kernel<kIntermediate, true>
                                   : fitq_down_operand_kernel<kIntermediate, false>;
    kernel<<<grid, 32 * (kIntermediate / 128), 0, stream>>>(
        routing, table, gate_up, operand, unscale, swiglu_limit);
    return ONECAT_OK;
  });
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_moe_fitq_forward(down_op)");
}

OnecatStatus launch_gemm_by_code(Code code, int hidden, int intermediate, int projs,
                                 int stride_projs, bool is_decode,
                                 bool is_block, const detail::GemmParams& p,
                                 int64_t max_tiles, int dev,
                                 cudaStream_t stream) {
  switch (code) {
    case Code::kPerExpert:
      return detail::dispatch_mixed_gemm(hidden, intermediate, stride_projs == 1, is_block, p,
                                         max_tiles, dev, stream);
    case Code::kT2:
      return detail::dispatch_gemm<Code::kT2>(hidden, intermediate, projs, stride_projs,
                                              is_decode, is_block, p, max_tiles,
                                              dev, stream);
    case Code::kT2p5:
      return detail::dispatch_gemm<Code::kT2p5>(hidden, intermediate, projs,
                                                stride_projs, is_decode,
                                                is_block, p, max_tiles, dev,
                                                stream);
    case Code::kT3:
      return detail::dispatch_gemm<Code::kT3>(hidden, intermediate, projs, stride_projs,
                                              is_decode, is_block, p, max_tiles,
                                              dev, stream);
    case Code::kT3p5:
      return detail::dispatch_gemm<Code::kT3p5>(hidden, intermediate, projs,
                                                stride_projs, is_decode,
                                                is_block, p, max_tiles, dev,
                                                stream);
    case Code::kT4:
      return detail::dispatch_gemm<Code::kT4>(hidden, intermediate, projs, stride_projs,
                                              is_decode, is_block, p, max_tiles,
                                              dev, stream);
    case Code::kT5:
      return detail::dispatch_gemm<Code::kT5>(hidden, intermediate, projs, stride_projs,
                                              is_decode, is_block, p, max_tiles,
                                              dev, stream);
    case Code::kT6:
      return detail::dispatch_gemm<Code::kT6>(hidden, intermediate, projs, stride_projs,
                                              is_decode, is_block, p, max_tiles,
                                              dev, stream);
    default:
      onecat::detail::set_last_error(
          "onecat_moe_fitq_forward: invalid code id %d",
          static_cast<int>(code));
      return ONECAT_ERR_INVALID_ARG;
  }
}

template <int kHidden, int OutMode>
OnecatStatus launch_combine_typed(bool is_decode, bool shared_down_signs,
                                  const float* down_result,
                                  const float* w_ptr, const Routing& routing,
                                  const int* table, int64_t assignments,
                                  int64_t rows, const float* addend, void* out_ptr,
                                  cudaStream_t stream) {
  if (is_decode) {
    const int64_t tasks = rows * (kHidden / 128);
    if (tasks > std::numeric_limits<int>::max()) {
      onecat::detail::set_last_error("onecat_moe_fitq_forward: combine grid overflow");
      return ONECAT_ERR_INVALID_ARG;
    }
    if (shared_down_signs) {
      fitq_combine_shared_signs_kernel<kHidden, OutMode>
          <<<static_cast<unsigned int>(tasks), 32, 0, stream>>>(
              down_result, w_ptr, routing, table, assignments, rows, addend, out_ptr);
    } else {
      fitq_combine_route_kernel<kHidden, OutMode>
          <<<static_cast<unsigned int>(tasks), 32 * served_top_k(kHidden), 0, stream>>>(
              down_result, w_ptr, routing, table, assignments, rows, addend, out_ptr);
    }
  } else {
    const int64_t blocks =
        (rows * (kHidden / 512) + kCombineWarps - 1) / kCombineWarps;
    if (blocks > std::numeric_limits<int>::max()) {
      onecat::detail::set_last_error("onecat_moe_fitq_forward: combine grid overflow");
      return ONECAT_ERR_INVALID_ARG;
    }
    fitq_combine_fp64_kernel<kHidden, OutMode>
        <<<static_cast<unsigned int>(blocks), 32 * kCombineWarps, 0, stream>>>(
            down_result, w_ptr, routing, table, assignments, rows, out_ptr);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_moe_fitq_forward(combine)");
}

template <int kHidden>
OnecatStatus launch_combine_words_hidden(const OnecatMoeFitqDesc* desc, const WordResults& down,
                                         const Routing& routing, const int* table,
                                         int64_t assignments, cudaStream_t stream) {
  const int64_t blocks = (int64_t(desc->num_tokens) * (kHidden / 512) + kCombineWarps - 1) / kCombineWarps;
  if (blocks > std::numeric_limits<int>::max()) {
    onecat::detail::set_last_error("onecat_moe_fitq_forward: combine grid overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  const auto pick = [&](auto mode) {
    constexpr int kMode = decltype(mode)::value;
    return desc->shared_down_signs ? fitq_combine_words_kernel<kHidden, kMode, true>
                                   : fitq_combine_words_kernel<kHidden, kMode, false>;
  };
  const auto kernel = desc->output_dtype == ONECAT_DTYPE_FP32   ? pick(std::integral_constant<int, 2>{})
                      : desc->output_dtype == ONECAT_DTYPE_FP16 ? pick(std::integral_constant<int, 1>{})
                                                                : pick(std::integral_constant<int, 0>{});
  kernel<<<static_cast<unsigned int>(blocks), 32 * kCombineWarps, 0, stream>>>(
      down, desc->topk_weights, routing, table, assignments, desc->num_tokens, desc->output);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_moe_fitq_forward(combine)");
}

OnecatStatus launch_combine_words(const OnecatMoeFitqDesc* desc, const WordResults& down,
                                  const Routing& routing, const int* table,
                                  int64_t assignments, cudaStream_t stream) {
  return with_hidden(desc->hidden_size, [&](auto h) {
    return launch_combine_words_hidden<decltype(h)::value>(desc, down, routing, table, assignments, stream);
  });
}

struct GateUpOperandCall {
  const OnecatMoeFitqDesc* desc;
  const Routing* routing;
  int* table;
  int64_t rows;
  unsigned char* operand;
  float* unscale;
  int64_t assignments;
  bool with_route;  // small decode step: this launch also writes the tables
  cudaStream_t stream;
};

template <int kHidden, typename InT>
OnecatStatus launch_gate_up_operand_as(const GateUpOperandCall& c) {
  const auto* x = static_cast<const InT*>(c.desc->hidden_states);
  const int rot = c.desc->rot_in_gu;
  if (c.with_route) {
    return launch_route_operand<kHidden, InT>(
        rot, x, *c.routing, c.table, static_cast<int>(c.assignments), c.rows,
        c.operand, c.unscale, c.stream);
  }
  const bool block = c.desc->act_mode == 1;
  const auto launch =
      c.desc->shared_gu_suh
          ? (block ? launch_gate_up_operand_typed<kHidden, true, true, InT>
                   : launch_gate_up_operand_typed<kHidden, false, true, InT>)
          : (block ? launch_gate_up_operand_typed<kHidden, true, false, InT>
                   : launch_gate_up_operand_typed<kHidden, false, false, InT>);
  return launch(rot, x, *c.routing, c.table, c.rows, c.operand, c.unscale,
                c.assignments, c.stream);
}

template <int kHidden>
OnecatStatus launch_gate_up_operand(const GateUpOperandCall& c) {
  return c.desc->input_dtype == ONECAT_DTYPE_FP16
             ? launch_gate_up_operand_as<kHidden, half>(c)
             : launch_gate_up_operand_as<kHidden, __nv_bfloat16>(c);
}

template <int kHidden>
OnecatStatus launch_combine(const OnecatMoeFitqDesc* desc, const float* down,
                            const Routing& routing, const int* table,
                            int64_t assignments, OnecatStream stream) {
  if (desc->addend_ready != nullptr) {
    const OnecatStatus st = onecat_stream_wait_event(stream, desc->addend_ready);
    if (st != ONECAT_OK) return st;
  }
  const auto launch = desc->output_dtype == ONECAT_DTYPE_FP32
                          ? launch_combine_typed<kHidden, 2>
                      : desc->output_dtype == ONECAT_DTYPE_FP16
                          ? launch_combine_typed<kHidden, 1>
                          : launch_combine_typed<kHidden, 0>;
  return launch(desc->is_decode, desc->shared_down_signs, down, desc->topk_weights, routing, table,
                assignments, desc->num_tokens, static_cast<const float*>(desc->addend), desc->output,
                onecat::detail::unwrap_stream(stream));
}

template <int kHidden, typename InT>
void launch_flow_open(const OnecatMoeFitqDesc* desc, const Routing& routing, int* position,
                      int assignments, const detail::FlowParams& f, cudaStream_t stream) {
  const int rot = desc->rot_in_gu;
  const auto kernel = rot == 128   ? fitq_flow_open_kernel<kHidden, 128, InT>
                      : rot == 256 ? fitq_flow_open_kernel<kHidden, 256, InT>
                      : rot == 512 ? fitq_flow_open_kernel<kHidden, 512, InT>
                                   : fitq_flow_open_kernel<kHidden, 1024, InT>;
  const size_t table_smem = 3 * sizeof(int) * static_cast<size_t>(desc->num_local_experts);
  kernel<<<static_cast<unsigned int>(desc->num_tokens + 1), operand_threads(kHidden), table_smem, stream>>>(
      static_cast<const InT*>(desc->hidden_states), routing, position, assignments, desc->num_tokens, f);
}

// A small step: tables and inputs, then gate, up, the activation and down in one launch, then the
// sums over the experts.
OnecatStatus forward_in_one_launch(const OnecatMoeFitqDesc* desc, const Routing& routing, OnecatStream stream) {
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int assignments = desc->num_tokens * desc->top_k;
  const detail::FlowPlan plan = detail::FlowPlan::make(desc->num_tokens, desc->top_k, desc->hidden_size, desc->intermediate_size);
  auto* const ws = static_cast<unsigned char*>(desc->workspace);
  int* const table = reinterpret_cast<int*>(ws + plan.table);
  detail::FlowParams f{};
  f.pointers = desc->packed_ptrs;
  f.header = table;
  f.tiles = reinterpret_cast<detail::FlowTile*>(ws + plan.tiles);
  f.opened = reinterpret_cast<detail::FlowOpened*>(ws + plan.opened);
  f.in = ws + plan.in;
  f.sums = reinterpret_cast<int*>(ws + plan.sums);
  f.down_in = ws + plan.down_in;
  f.out = reinterpret_cast<float*>(ws + plan.out);
  f.gate_up_unit = desc->gate_unit;
  f.down_unit = desc->down_unit;
  f.swiglu_limit = desc->swiglu_limit;
  f.max_tiles = std::min(assignments, assignments / kDecodeTileRows + desc->num_local_experts + 1);

  int* const position = table + RouteLayout::position_offset(assignments);
  return with_hidden(desc->hidden_size, [&](auto h) {
    constexpr int kHidden = decltype(h)::value;
    const auto open = desc->input_dtype == ONECAT_DTYPE_FP16 ? launch_flow_open<kHidden, half>
                                                             : launch_flow_open<kHidden, __nv_bfloat16>;
    open(desc, routing, position, assignments, f, cu_stream);
    OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(), "onecat_moe_fitq_forward(tables + inputs)");
    if (st != ONECAT_OK) return st;
    st = detail::launch_flow(desc->num_tokens, kHidden, desc->intermediate_size, f, cu_stream);
    if (st != ONECAT_OK) return st;
    return launch_combine<kHidden>(desc, f.out, routing, table, assignments, stream);
  });
}

}  // namespace
}  // namespace onecat::fitq

extern "C" {

OnecatStatus onecat_moe_fitq_workspace_bytes(int32_t max_tokens,
                                             int32_t hidden_size,
                                             int32_t intermediate_size,
                                             int32_t top_k,
                                             int32_t num_local_experts,
                                             int32_t down_code,
                                             bool shared_gu_suh,
                                             size_t* out_bytes) {
  using namespace onecat::fitq;
  if (!out_bytes || max_tokens < 0 || top_k < 0 || num_local_experts < 0) {
    onecat::detail::set_last_error(
        "onecat_moe_fitq_workspace_bytes: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!served_shape(hidden_size, intermediate_size)) {
    onecat::detail::set_last_error(
        "onecat_moe_fitq_workspace_bytes: unsupported shape (%d, %d)",
        hidden_size, intermediate_size);
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (num_local_experts == 0 || max_tokens == 0) {
    *out_bytes = 0;
    return ONECAT_OK;
  }
  WorkspacePlan plan{};
  if (!plan_step(max_tokens, top_k, hidden_size, intermediate_size, down_code, shared_gu_suh, &plan)) {
    onecat::detail::set_last_error(
        "onecat_moe_fitq_workspace_bytes: workspace size overflow");
    return ONECAT_ERR_INVALID_ARG;
  }
  int64_t bytes = plan.total_bytes;
  // A small step in one launch needs more than its share, so the largest one counts as well.
  const auto small = std::min<int64_t>(max_tokens, kSmallStepTokens);
  if (in_one_launch(small, hidden_size, true, down_code)) {
    for (const int64_t tokens : {small, std::min(small, detail::kMidTokens), std::min(small, detail::kFewTokens)})
      bytes = std::max(bytes, detail::FlowPlan::make(tokens, top_k, hidden_size, intermediate_size).total_bytes);
  }
  *out_bytes = static_cast<size_t>(bytes);
  return ONECAT_OK;
}

OnecatStatus onecat_moe_fitq_forward(OnecatSession sess,
                                     const OnecatMoeFitqDesc* desc,
                                     OnecatStream stream) {
  using namespace onecat::fitq;
  if (!desc) {
    onecat::detail::set_last_error("onecat_moe_fitq_forward: desc is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0) {
    onecat::detail::set_last_error("onecat_moe_fitq_forward: negative num_tokens");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (!desc->hidden_states || !desc->topk_ids || !desc->topk_weights ||
      !desc->packed_ptrs || !desc->output || !desc->workspace ||
      !served_shape(desc->hidden_size, desc->intermediate_size) ||
      desc->top_k != served_top_k(desc->hidden_size) || desc->num_local_experts <= 0 ||
      desc->num_local_experts > kMaxExperts ||
      desc->num_global_experts <= 0 || !served_rot_in_gu(desc->rot_in_gu) ||
      (desc->act_mode != 0 && desc->act_mode != 1) ||
      (desc->is_decode && desc->act_mode != 0) ||
      (desc->addend != nullptr &&
       !in_one_launch(desc->num_tokens, desc->hidden_size, desc->is_decode, desc->down_code)) ||
      (desc->gate_code == static_cast<int32_t>(Code::kPerExpert) &&
       (desc->up_code != desc->gate_code || desc->down_code != desc->gate_code ||
        desc->up_unit != desc->gate_unit || !desc->shared_gu_suh)) ||
      desc->gate_code < 0 || desc->gate_code >= static_cast<int32_t>(Code::kCount) ||
      desc->up_code < 0 || desc->up_code >= static_cast<int32_t>(Code::kCount) ||
      desc->down_code < 0 || desc->down_code >= static_cast<int32_t>(Code::kCount) ||
      !std::isfinite(desc->gate_unit) || desc->gate_unit <= 0.0f ||
      !std::isfinite(desc->up_unit) || desc->up_unit <= 0.0f ||
      !std::isfinite(desc->down_unit) || desc->down_unit <= 0.0f ||
      (desc->input_dtype != ONECAT_DTYPE_BF16 &&
       desc->input_dtype != ONECAT_DTYPE_FP16) ||
      (desc->output_dtype != ONECAT_DTYPE_BF16 &&
       desc->output_dtype != ONECAT_DTYPE_FP16 &&
       desc->output_dtype != ONECAT_DTYPE_FP32)) {
    onecat::detail::set_last_error("onecat_moe_fitq_forward: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((reinterpret_cast<uintptr_t>(desc->workspace) & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_moe_fitq_forward: workspace must be 16-byte aligned");
    return ONECAT_ERR_INVALID_ARG;
  }

  const bool one_launch = in_one_launch(desc->num_tokens, desc->hidden_size, desc->is_decode, desc->down_code);
  WorkspacePlan plan{};
  if (one_launch) {
    plan.total_bytes = detail::FlowPlan::make(desc->num_tokens, desc->top_k, desc->hidden_size, desc->intermediate_size).total_bytes;
  } else if (!plan_step(desc->num_tokens, desc->top_k, desc->hidden_size, desc->intermediate_size,
                        desc->down_code, desc->shared_gu_suh, &plan)) {
    plan.total_bytes = std::numeric_limits<int64_t>::max();
  }
  if (desc->workspace_bytes < static_cast<size_t>(plan.total_bytes)) {
    onecat::detail::set_last_error(
        "onecat_moe_fitq_forward: workspace too small (need %lld, got %zu)",
        static_cast<long long>(plan.total_bytes), desc->workspace_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }

  const int dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const Routing routing{desc->topk_ids,         desc->expert_map,
                        desc->packed_ptrs,      desc->num_global_experts,
                        desc->num_local_experts, desc->top_k,
                        desc->ids_i64,          desc->map_i64};
  if (one_launch) return forward_in_one_launch(desc, routing, stream);

  const int64_t assignments = int64_t(desc->num_tokens) * desc->top_k;
  auto* ws = static_cast<unsigned char*>(desc->workspace);
  unsigned char* operand = ws;
  float* gate_up = reinterpret_cast<float*>(ws + plan.gu_out_off);
  float* down_result = reinterpret_cast<float*>(ws + plan.dn_out_off);
  float* unscale = reinterpret_cast<float*>(ws + plan.unscale_off);
  int* table = reinterpret_cast<int*>(ws + plan.table_off);

  // Experts with codes of their own have only the kernels of large steps here, which leave the
  // results of down as 16-bit words.
  const bool words = desc->down_code == static_cast<int32_t>(Code::kPerExpert);
  const bool is_decode = desc->is_decode && !words;
  const int tile_rows = is_decode ? kDecodeTileRows : kPrefillTileRows;
  const size_t route_smem =
      static_cast<size_t>(3 * desc->num_local_experts + 1) * sizeof(int);
  // One launch for tables and operands (act_mode is 0 for decode).
  const bool small = is_decode && desc->shared_gu_suh &&
                     assignments <= operand_threads(desc->hidden_size);
  if (small) {
    // Launched below together with the operands.
  } else if (is_decode) {
    fitq_route_kernel<kDecodeTileRows><<<1, kRouteThreads, route_smem, cu_stream>>>(
        routing, assignments, table);
  } else {
    fitq_route_kernel<kPrefillTileRows><<<1, kRouteThreads, route_smem, cu_stream>>>(
        routing, assignments, table);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_moe_fitq_forward(route)");
  if (st != ONECAT_OK) return st;

  const bool is_block = (desc->act_mode == 1);
  const int64_t rows = desc->num_tokens;
  const int64_t max_tiles = std::min<int64_t>(
      assignments,
      assignments / tile_rows +
          std::min<int64_t>(desc->num_local_experts, assignments) + 1);
  const int inter = desc->intermediate_size;

  const GateUpOperandCall gu{desc,       &routing, table,       rows,
                             operand,    unscale,  assignments, small,
                             cu_stream};
  st = with_hidden(desc->hidden_size, [&](auto h) {
    return launch_gate_up_operand<decltype(h)::value>(gu);
  });
  if (st != ONECAT_OK) return st;

  detail::GemmParams p{};
  p.table = table;
  p.assignments = assignments;
  p.pointers = routing.pointers;
  p.operand = operand;
  p.unscale = unscale;
  p.out = gate_up;
  p.shared_op = desc->shared_gu_suh;

  const auto gc = static_cast<Code>(desc->gate_code);
  const auto uc = static_cast<Code>(desc->up_code);
  const auto dc = static_cast<Code>(desc->down_code);
  if (gc == uc && desc->gate_unit == desc->up_unit) {
    p.unit = desc->gate_unit;
    p.first_proj = 0;
    st = launch_gemm_by_code(gc, desc->hidden_size, inter, 2, 2, is_decode, is_block, p,
                             max_tiles, dev, cu_stream);
    if (st != ONECAT_OK) return st;
  } else {
    p.unit = desc->gate_unit;
    p.first_proj = 0;
    st = launch_gemm_by_code(gc, desc->hidden_size, inter, 1, 2, is_decode, is_block, p,
                             max_tiles, dev, cu_stream);
    if (st != ONECAT_OK) return st;
    p.unit = desc->up_unit;
    p.first_proj = 1;
    st = launch_gemm_by_code(uc, desc->hidden_size, inter, 1, 2, is_decode, is_block, p,
                             max_tiles, dev, cu_stream);
    if (st != ONECAT_OK) return st;
  }

  const float limit = desc->swiglu_limit;  // <= 0 leaves SwiGLU unclamped
  st = launch_down_operand(inter, routing, table, gate_up, operand, unscale,
                           assignments, limit, is_block, words, cu_stream);
  if (st != ONECAT_OK) return st;

  p.out = down_result;
  p.unit = desc->down_unit;
  p.first_proj = 2;
  p.shared_op = false;
  st = launch_gemm_by_code(dc, desc->hidden_size, inter, 1, 1, is_decode, is_block, p,
                           max_tiles, dev, cu_stream);
  if (st != ONECAT_OK) return st;

  if (words) {
    const WordResults results{reinterpret_cast<const unsigned char*>(down_result), unscale, desc->down_unit};
    return launch_combine_words(desc, results, routing, table, assignments, cu_stream);
  }
  return with_hidden(desc->hidden_size, [&](auto h) {
    return launch_combine<decltype(h)::value>(desc, down_result, routing, table,
                                              assignments, stream);
  });
}

}  // extern "C"
