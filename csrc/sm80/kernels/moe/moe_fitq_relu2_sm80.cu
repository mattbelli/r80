// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Ampere SM80 FITQ clamped-ReLU^2 latent MoE.
//   Launch 1: route tables (one CTA) and the rotated INT8 operand (the others).
//   Launch 2: first trellis GEMM through activation and second rotation.
//   Launch 3: second trellis GEMM through output rotation, into route slots.
//   Launch 4: fixed-order route sum (skipped when the caller defers it).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "../common/sm70_common.cuh"
#include "fitq_relu2.cuh"
#include "fitq_staging.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace onecat::fitq::relu2 {
namespace {

constexpr int kRouteWarps = 12;
constexpr int kRouteThreads = 32 * kRouteWarps;
constexpr int kDecodeTokens = 128;  // kDecodeRows tiles up to here
constexpr int kDeferTokens = 1024;
constexpr int kBatchTokens = 4096;  // larger prefills run in batches

struct RouteArgs {
  const void* x;
  const int32_t* ids;
  const OnecatFitqRelu2Expert* experts;
  const uint32_t* signs;
  uint32_t* items;
  W1Tile* w1;
  W2Tile* w2;
  int32_t* sorted;
  uint8_t* op;
  int tokens;
  int top_k;
  int num_experts;
  int hidden;
  int max_tiles;
  int max_items;
  int widest;  // column blocks of max_inter
  float centre;
};

// Largest r with at[r] <= key.
__device__ __forceinline__ int find_rank(const int* at, int n, int key) {
  int lo = 0;
  int hi = n;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (at[mid] <= key) lo = mid;
    else hi = mid;
  }
  return lo;
}

// Up to 8 tokens an expert has at most 8 rows, hence exactly one tile, and each
// assignment can have its own thread: no per-expert arrays, scans or searches.
__host__ __device__ constexpr bool small_route(int tokens, int top_k) {
  return tokens <= 8 && tokens * top_k <= kRouteThreads;
}

__device__ __forceinline__ void build_tables_small(const RouteArgs& p) {
  extern __shared__ __align__(16) int route_smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int total = p.tokens * p.top_k;
  const int padded = (total + 3) & ~3;
  int* const slot = route_smem;  // [padded][8] rows of each leading assignment
  int16_t* const tok = reinterpret_cast<int16_t*>(slot + 8 * padded);
  int* const id = slot + 12 * padded;
  int* const key = id + padded;  // (width << 4 | rows) of a leader, else -1
  int* const item_at = key + padded;

  int mine = -1;
  if (tid < padded) {
    if (tid < total) {
      mine = p.ids[tid];
      if (mine >= p.num_experts) mine = -1;
    }
    id[tid] = mine < 0 ? -1 - tid : mine;
#pragma unroll
    for (int q = 0; q < 2; ++q)
      reinterpret_cast<uint4*>(slot + 8 * tid)[q] = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(tok + 8 * tid) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  // The expert record travels while the scan below runs.
  OnecatFitqRelu2Expert e{};
  int leader = -1;
  int count = 0;
  if (mine >= 0) {
    const OnecatFitqRelu2Expert* const src = p.experts + mine;
    e.w1_off = src->w1_off;
    e.w2_off = src->w2_off;
    e.w1_svh_off = src->w1_svh_off;
    e.w2_svh_off = src->w2_svh_off;
    e.w2_isign_off = src->w2_isign_off;
    e.inter = src->inter;
    e.w1_unit = src->w1_unit;
    e.w2_unit = src->w2_unit;
    int before = 0;
    for (int a = 0; a < total; a += 4) {
      const int4 v = *reinterpret_cast<const int4*>(id + a);
      const int same = (v.x == mine) | ((v.y == mine) << 1) |
                       ((v.z == mine) << 2) | ((v.w == mine) << 3);
      if (same == 0) continue;
      if (leader < 0) leader = a + __ffs(same) - 1;
      count += __popc(same);
      const int below = tid - a;  // entries of this group before this one
      before += __popc(same & (below >= 4 ? 15 : (below > 0 ? (1 << below) - 1 : 0)));
    }
    slot[8 * leader + before] = tid;
    tok[8 * leader + before] = static_cast<int16_t>(tid / p.top_k);
  }
  if (tid < padded) key[tid] = leader == tid ? ((e.inter << 4) | count) : -1;
  __syncthreads();

  // Every thread learns the totals; leaders also learn their rank and offsets.
  const int own = leader == tid && mine >= 0 ? e.inter : -1;
  int n = 0, num_items = 0, rank = 0, first = 0, item = 0;
  for (int a = 0; a < total; a += 4) {
    const int4 v = *reinterpret_cast<const int4*>(key + a);
    const int k4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int live = k4[q] >= 0;
      const int w = k4[q] >> 4;
      const int blocks = live ? (w + kColBlock - 1) / kColBlock : 0;
      const bool ahead = live && (w > own || (w == own && a + q < tid));
      n += live;
      num_items += blocks;
      rank += ahead;
      first += ahead ? (k4[q] & 15) : 0;
      item += ahead ? blocks : 0;
    }
  }
  if (own >= 0) {
    W1Tile* const t1 = p.w1 + rank;
    t1->w_off = e.w1_off;
    t1->svh_off = e.w1_svh_off;
    t1->isign_off = e.w2_isign_off;
    t1->first = first;
    t1->rows = count;
    t1->inter = own;
    t1->unit = e.w1_unit;
    const uint4 tk = *reinterpret_cast<const uint4*>(tok + 8 * tid);
    reinterpret_cast<uint2*>(t1->tok)[0] = make_uint2(tk.x, tk.y);
    reinterpret_cast<uint2*>(t1->tok)[1] = make_uint2(tk.z, tk.w);
    W2Tile* const t2 = p.w2 + rank;
    t2->w_off = e.w2_off;
    t2->svh_off = e.w2_svh_off;
    t2->first = first;
    t2->rows = count;
    t2->inter = own;
    t2->unit = e.w2_unit;
#pragma unroll
    for (int q = 0; q < 2; ++q)
      reinterpret_cast<uint4*>(t2->slot)[q] =
          reinterpret_cast<const uint4*>(slot + 8 * tid)[q];
    item_at[rank] = item;
  }
  if (tid == 0) item_at[n] = num_items;
  __syncthreads();

  for (int k = tid; k < n * p.widest; k += kRouteThreads) {
    const int r = k / p.widest;
    const int at = item_at[r] + k - r * p.widest;
    if (at < item_at[r + 1])
      p.items[at] = (static_cast<uint32_t>(r) << kItemShift) |
                    static_cast<uint32_t>(k - r * p.widest);
  }
  for (int k = num_items + tid; k < p.max_items; k += kRouteThreads)
    p.items[k] = kNoItem;
  for (int t = n + tid; t < p.max_tiles; t += kRouteThreads) p.w2[t].rows = 0;
}

int64_t route_smem_ints(int64_t assignments, int64_t experts, int rows) {
  const int64_t n = std::min(assignments, experts);
  return experts + 7 * n + 2 + (rows == 8 ? assignments : 0);
}

template <int R>
__device__ void build_tables(const RouteArgs& p) {
  extern __shared__ int route_smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  constexpr int T = kRouteThreads;
  const int total = p.tokens * p.top_k;
  const int cap = min(total, p.num_experts);
  int* const cursor = route_smem;  // rows per expert, later the next free row
  int* const expert = cursor + p.num_experts;
  int* const rows = expert + cap;
  int* const begin = rows + cap;
  int* const inter = begin + cap;
  int* const order = inter + cap;  // rank -> active index, widest expert first
  int* const tile_at = order + cap;
  int* const item_at = tile_at + cap + 1;
  int* const sorted = item_at + cap + 1;

  for (int e = tid; e < p.num_experts; e += T) cursor[e] = 0;
  __syncthreads();
  for (int a = tid; a < total; a += T) {
    const int e = p.ids[a];
    if (e >= 0 && e < p.num_experts) atomicAdd(&cursor[e], 1);
  }
  __syncthreads();

  const int per = (p.num_experts + T - 1) / T;
  const int e0 = min(p.num_experts, tid * per);
  const int e1 = min(p.num_experts, e0 + per);
  int live = 0;
  int used = 0;
  for (int e = e0; e < e1; ++e) {
    live += cursor[e] > 0;
    used += cursor[e];
  }
  int at, row_at, n, row_total;
  block_scan2(live, used, at, row_at, n, row_total);
  for (int e = e0; e < e1; ++e) {
    const int count = cursor[e];
    if (count == 0) continue;
    expert[at] = e;
    rows[at] = count;
    begin[at] = row_at;
    inter[at] = p.experts[e].inter;
    cursor[e] = row_at;
    row_at += count;
    ++at;
  }
  __syncthreads();

  for (int i = warp; i < n; i += kRouteWarps) {
    const int key = inter[i];
    int rank = 0, tiles = 0, items = 0;
    for (int j = lane; j < n; j += 32) {
      const int kj = inter[j];
      if (kj > key || (kj == key && j < i)) {
        const int t = (rows[j] + R - 1) / R;
        ++rank;
        tiles += t;
        items += t * ((kj + kColBlock - 1) / kColBlock);
      }
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      rank += __shfl_xor_sync(0xffffffffu, rank, d);
      tiles += __shfl_xor_sync(0xffffffffu, tiles, d);
      items += __shfl_xor_sync(0xffffffffu, items, d);
    }
    if (lane == 0) {
      order[rank] = i;
      tile_at[rank] = tiles;
      item_at[rank] = items;
      if (rank == n - 1) {
        const int t = (rows[i] + R - 1) / R;
        tile_at[n] = tiles + t;
        item_at[n] = items + t * ((key + kColBlock - 1) / kColBlock);
      }
    }
  }
  for (int a = tid; a < total; a += T) {
    const int e = p.ids[a];
    if (e < 0 || e >= p.num_experts) continue;
    const int pos = atomicAdd(&cursor[e], 1);
    if constexpr (R == 8) sorted[pos] = a;
    else p.sorted[pos] = a;
  }
  __syncthreads();

  const int num_tiles = n > 0 ? tile_at[n] : 0;
  const int num_items = n > 0 ? item_at[n] : 0;
  for (int t = tid; t < p.max_tiles; t += T) {
    W1Tile* const t1 = p.w1 + t;
    W2Tile* const t2 = p.w2 + t;
    if (t >= num_tiles) {
      t2->rows = 0;
      continue;
    }
    const int r = find_rank(tile_at, n, t);
    const int i = order[r];
    const int skip = (t - tile_at[r]) * R;
    const OnecatFitqRelu2Expert* const e = p.experts + expert[i];
    const int first = begin[i] + skip;
    const int count = min(R, rows[i] - skip);
    t1->w_off = e->w1_off;
    t1->svh_off = e->w1_svh_off;
    t1->isign_off = e->w2_isign_off;
    t1->unit = e->w1_unit;
    t2->w_off = e->w2_off;
    t2->svh_off = e->w2_svh_off;
    t2->unit = e->w2_unit;
    t1->first = t2->first = first;
    t1->rows = t2->rows = count;
    t1->inter = t2->inter = inter[i];
    if constexpr (R == 8) {
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int a = q < count ? sorted[first + q] : 0;
        t1->tok[q] = static_cast<int16_t>(a / p.top_k);
        t2->slot[q] = a;
      }
    }
  }
  for (int k = tid; k < p.max_items; k += T) {
    if (k >= num_items) {
      p.items[k] = kNoItem;
      continue;
    }
    const int r = find_rank(item_at, n, k);
    const int blocks = (inter[order[r]] + kColBlock - 1) / kColBlock;
    const int j = (k - item_at[r]) / blocks;
    p.items[k] = (static_cast<uint32_t>(tile_at[r] + j) << kItemShift) |
                 static_cast<uint32_t>(k - item_at[r] - j * blocks);
  }
}

template <typename InT>
__device__ __forceinline__ void load_quad(const InT* x, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(x);
  if constexpr (std::is_same_v<InT, half>) {
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[0] = a.x;
    v[1] = a.y;
    v[2] = b.x;
    v[3] = b.y;
  } else {
    v[0] = __uint_as_float(u.x << 16);
    v[1] = __uint_as_float(u.x & 0xFFFF0000u);
    v[2] = __uint_as_float(u.y << 16);
    v[3] = __uint_as_float(u.y & 0xFFFF0000u);
  }
}

// Each warp rotates 128 inputs of one token and writes two INT8 groups.
template <typename InT>
__device__ __forceinline__ void build_operand(const RouteArgs& p) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int per = p.hidden / 128;
  const int64_t unit =
      static_cast<int64_t>(blockIdx.x - 1) * kRouteWarps + (threadIdx.x >> 5);
  const int64_t tok = unit / per;
  if (tok >= p.tokens) return;
  const int col = static_cast<int>(unit - tok * per) * 128 + 4 * lane;
  float v[4];
  load_quad(static_cast<const InT*>(p.x) + tok * p.hidden + col, v);
  const uint32_t bits = p.signs[col >> 5] >> (col & 31);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = flip(v[i], bits << (31 - i));
  hadamard128_quad(v, lane);
  float peak = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                     fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int d = 8; d >= 1; d >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
  const float qs = peak > 0.0f ? 127.0f / peak : 0.0f;
  int sum = 0;
  uint32_t word = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = i8_quant(v[i], qs);
    sum += q;
    word |= static_cast<uint32_t>(q & 0xFF) << (8 * i);
  }
#pragma unroll
  for (int d = 8; d >= 1; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
  uint8_t* const row = p.op + tok * row_stride(p.hidden);
  *reinterpret_cast<uint32_t*>(row + col) = word;
  if ((lane & 15) == 0) {
    const float scale = peak * (1.0f / 127.0f);
    float* const m = reinterpret_cast<float*>(row + p.hidden);
    m[col / kChunk] = scale;
    m[meta_stride(p.hidden) / 4 + col / kChunk] =
        p.centre * static_cast<float>(sum) * scale;
  }
}

template <int R, bool kSmall, typename InT>
__global__ __launch_bounds__(kRouteThreads) void fitq_relu2_route_kernel(
    const RouteArgs p) {
  if (blockIdx.x != 0) {
    build_operand<InT>(p);
  } else if constexpr (kSmall) {
    build_tables_small(p);
  } else {
    build_tables<R>(p);
  }
}

template <bool kHalfSlots, int OutMode>
__global__ __launch_bounds__(256) void fitq_relu2_sum_kernel(
    const void* __restrict__ slots, const int32_t* __restrict__ ids,
    const float* __restrict__ weights, void* __restrict__ out, int tokens,
    int top_k, int hidden, int num_experts) {
  const int per = hidden / 8;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t tok = idx / per;
  if (tok >= tokens) return;
  const int64_t col = (idx - tok * per) * 8;
  float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 0; k < top_k; ++k) {
    const int64_t a = tok * top_k + k;
    const int id = ids[a];
    if (id < 0 || id >= num_experts) continue;
    const float w = weights[a];
    float v[8];
    if constexpr (kHalfSlots) {
      load8(static_cast<const half*>(slots) + a * hidden + col, true, v);
    } else {
      load8(static_cast<const float*>(slots) + a * hidden + col, v);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[i] = fmaf(w, v[i], sum[i]);
  }
  store8_out<OutMode>(out, tok * hidden + col, aligned16(out), sum);
}

struct Plan {
  int rows;
  int64_t max_tiles;
  int64_t max_items;
  int64_t items, w1, w2, sorted, op1, op2, slots, total;

  static bool make(int64_t tokens, int64_t hidden, int64_t max_inter,
                   int64_t top_k, int64_t experts, bool defer, Plan* out) {
    const int64_t a = tokens * top_k;
    Plan q{};
    q.rows = (defer || tokens <= kDecodeTokens) ? kDecodeRows : kPrefillRows;
    q.max_tiles = std::min(a, a / q.rows + std::min(a, experts));
    q.max_items = q.max_tiles * ((max_inter + kColBlock - 1) / kColBlock);
    if (q.max_items > std::numeric_limits<int>::max() ||
        q.max_tiles * (hidden / kColBlock) > std::numeric_limits<int>::max() ||
        q.max_tiles >= (int64_t{1} << (32 - kItemShift)))
      return false;
    const auto take = [&](int64_t bytes) {
      const int64_t at = q.total;
      q.total += (bytes + 255) & ~int64_t(255);
      return at;
    };
    q.items = take(q.max_items * 4);
    q.w1 = take(q.max_tiles * static_cast<int64_t>(sizeof(W1Tile)));
    q.w2 = take(q.max_tiles * static_cast<int64_t>(sizeof(W2Tile)));
    q.sorted = take(q.rows == 8 ? 0 : a * 4);
    q.op1 = take(tokens * row_stride(hidden));
    q.op2 = take(a * row_stride(max_inter));
    q.slots = take(defer ? 0 : a * hidden * (q.rows == 8 ? 4 : 2));
    *out = q;
    return true;
  }
};

bool valid_shape(int64_t hidden, int64_t max_inter, int64_t top_k,
                 int64_t experts) {
  return hidden >= 128 && hidden % 128 == 0 && hidden <= 8192 &&
         max_inter >= 64 && max_inter % 64 == 0 && max_inter <= 65536 &&
         top_k >= 1 && top_k <= 64 && experts >= 1 && experts <= kMaxExperts;
}

bool code_centre(int32_t code, float* centre) {
  switch (static_cast<Code>(code)) {
#define FITQ_RELU2_CODE(C)                      \
  case C:                                       \
    *centre = CodeSpec<C>::kCentre;             \
    return true;
    FITQ_RELU2_CODE(Code::kT2) FITQ_RELU2_CODE(Code::kT2p5)
    FITQ_RELU2_CODE(Code::kT3) FITQ_RELU2_CODE(Code::kT3p5)
    FITQ_RELU2_CODE(Code::kT4) FITQ_RELU2_CODE(Code::kT5)
    FITQ_RELU2_CODE(Code::kT6)
#undef FITQ_RELU2_CODE
    default:
      return false;
  }
}

template <int R, bool kSmall>
OnecatStatus launch_route(const RouteArgs& p, bool bf16, cudaStream_t stream) {
  const int64_t assignments = int64_t{p.tokens} * p.top_k;
  const size_t smem = static_cast<size_t>(
      4 * (kSmall ? 15 * (assignments + 4) + 16
                  : route_smem_ints(assignments, p.num_experts, R)));
  const int64_t units = int64_t{p.tokens} * (p.hidden / 128);
  const unsigned int grid =
      1u + static_cast<unsigned int>((units + kRouteWarps - 1) / kRouteWarps);
  auto* const kern = bf16 ? fitq_relu2_route_kernel<R, kSmall, __nv_bfloat16>
                          : fitq_relu2_route_kernel<R, kSmall, half>;
  if (smem > 48 * 1024) {
    ONECAT_CUDA_CHECK(cudaFuncSetAttribute(
        kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024));
  }
  kern<<<grid, kRouteThreads, smem, stream>>>(p);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_moe_fitq_relu2_forward(route)");
}

template <bool kHalfSlots>
OnecatStatus launch_sum(const OnecatMoeFitqRelu2Desc& d, const void* slots,
                        const int32_t* ids, const float* weights, void* out,
                        int tokens, cudaStream_t stream) {
  const int64_t threads = int64_t{tokens} * (d.hidden_size / 8);
  const unsigned int grid = static_cast<unsigned int>((threads + 255) / 256);
  auto* const kern =
      d.output_dtype == ONECAT_DTYPE_BF16  ? fitq_relu2_sum_kernel<kHalfSlots, 0>
      : d.output_dtype == ONECAT_DTYPE_FP16 ? fitq_relu2_sum_kernel<kHalfSlots, 1>
                                            : fitq_relu2_sum_kernel<kHalfSlots, 2>;
  kern<<<grid, 256, 0, stream>>>(slots, ids, weights, out, tokens, d.top_k,
                                 d.hidden_size, d.num_experts);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_moe_fitq_relu2_forward(sum)");
}

OnecatStatus invalid(const char* what) {
  onecat::detail::set_last_error("onecat_moe_fitq_relu2: %s", what);
  return ONECAT_ERR_INVALID_ARG;
}

OnecatStatus forward_batch(const OnecatMoeFitqRelu2Desc& d, int64_t token0,
                           int tokens, int dev, cudaStream_t stream) {
  Plan plan{};
  float centre1 = 0.0f, centre2 = 0.0f;
  if (!code_centre(d.w1_code, &centre1) ||
      !code_centre(d.w2_code, &centre2))
    return invalid("unknown code id");
  if (!Plan::make(tokens, d.hidden_size, d.max_inter, d.top_k, d.num_experts,
                  d.defer_route_sum, &plan) ||
      d.workspace_bytes < static_cast<size_t>(plan.total)) {
    onecat::detail::set_last_error(
        "onecat_moe_fitq_relu2_forward: workspace too small (need %lld, got %zu)",
        static_cast<long long>(plan.total), d.workspace_bytes);
    return ONECAT_ERR_INVALID_ARG;
  }
  auto* const ws = static_cast<uint8_t*>(d.workspace);
  const bool bf16 = d.input_dtype == ONECAT_DTYPE_BF16;
  const int32_t* const ids = d.expert_ids + token0 * d.top_k;
  const float* const weights = d.expert_weights + token0 * d.top_k;
  const size_t out_size = d.output_dtype == ONECAT_DTYPE_FP32 ? 4 : 2;
  void* const slots = d.defer_route_sum ? d.output : ws + plan.slots;

  RouteArgs route{};
  route.x = static_cast<const uint8_t*>(d.hidden_states) +
            token0 * d.hidden_size * 2;
  route.ids = ids;
  route.experts = d.experts;
  route.signs = d.w1_in_signs;
  route.items = reinterpret_cast<uint32_t*>(ws + plan.items);
  route.w1 = reinterpret_cast<W1Tile*>(ws + plan.w1);
  route.w2 = reinterpret_cast<W2Tile*>(ws + plan.w2);
  route.sorted = reinterpret_cast<int32_t*>(ws + plan.sorted);
  route.op = ws + plan.op1;
  route.tokens = tokens;
  route.top_k = d.top_k;
  route.num_experts = d.num_experts;
  route.hidden = d.hidden_size;
  route.max_tiles = static_cast<int>(plan.max_tiles);
  route.max_items = static_cast<int>(plan.max_items);
  route.widest = (d.max_inter + kColBlock - 1) / kColBlock;
  route.centre = centre1;
  const bool decode = plan.rows == 8;
  OnecatStatus st = small_route(tokens, d.top_k)
                        ? launch_route<8, true>(route, bf16, stream)
                    : decode ? launch_route<8, false>(route, bf16, stream)
                             : launch_route<kPrefillRows, false>(route, bf16, stream);
  if (st != ONECAT_OK) return st;

  GemmArgs g{};
  g.items = route.items;
  g.w1 = route.w1;
  g.w2 = route.w2;
  g.sorted = route.sorted;
  g.pool = static_cast<const uint8_t*>(d.pool);
  g.src = ws + plan.op1;
  g.dst = ws + plan.op2;
  g.src_kmax = d.hidden_size;
  g.dst_kmax = d.max_inter;
  g.hidden = d.hidden_size;
  g.top_k = d.top_k;
  g.limit = d.clamp_limit;
  g.next_centre = centre2;
  st = dispatch_gemm(d.w1_code, true, decode, g, plan.max_items, dev, stream);
  if (st != ONECAT_OK) return st;

  g.src = ws + plan.op2;
  g.dst = static_cast<uint8_t*>(slots);
  g.src_kmax = d.max_inter;
  st = dispatch_gemm(d.w2_code, false, decode, g,
                     plan.max_tiles * (d.hidden_size / kColBlock), dev, stream);
  if (st != ONECAT_OK || d.defer_route_sum) return st;

  void* const out = static_cast<uint8_t*>(d.output) +
                    token0 * d.hidden_size * static_cast<int64_t>(out_size);
  return decode ? launch_sum<false>(d, slots, ids, weights, out, tokens, stream)
                : launch_sum<true>(d, slots, ids, weights, out, tokens, stream);
}

}  // namespace
}  // namespace onecat::fitq::relu2

extern "C" OnecatStatus onecat_moe_fitq_relu2_workspace_bytes(
    int32_t max_tokens, int32_t hidden_size, int32_t max_inter, int32_t top_k,
    int32_t num_experts, size_t* out_bytes) {
  using namespace onecat::fitq::relu2;
  if (out_bytes == nullptr || max_tokens < 0 ||
      !valid_shape(hidden_size, max_inter, top_k, num_experts))
    return invalid("unsupported workspace shape");
  *out_bytes = 0;
  // A caller may later pass fewer tokens, or defer the sum: cover every mode.
  const int32_t full = std::min(max_tokens, kBatchTokens);
  for (const int32_t tokens : {std::min(full, kDecodeTokens), full,
                               std::min(full, kDeferTokens)}) {
    for (const bool defer : {false, true}) {
      if (tokens == 0 || (defer && tokens > kDeferTokens)) continue;
      Plan plan{};
      if (!Plan::make(tokens, hidden_size, max_inter, top_k, num_experts, defer,
                      &plan))
        return invalid("workspace size overflow");
      *out_bytes = std::max(*out_bytes, static_cast<size_t>(plan.total));
    }
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_fitq_relu2_forward(
    OnecatSession sess, const OnecatMoeFitqRelu2Desc* desc,
    OnecatStream stream) {
  using namespace onecat::fitq::relu2;
  if (desc == nullptr || desc->num_tokens < 0) return invalid("bad descriptor");
  const OnecatMoeFitqRelu2Desc& d = *desc;
  if (d.num_tokens == 0) return ONECAT_OK;
  if (!d.hidden_states || !d.expert_ids || !d.pool || !d.experts ||
      !d.w1_in_signs || !d.output || !d.workspace ||
      (!d.defer_route_sum && !d.expert_weights))
    return invalid("null pointer in descriptor");
  if (!valid_shape(d.hidden_size, d.max_inter, d.top_k, d.num_experts))
    return invalid("unsupported shape");
  if ((d.input_dtype != ONECAT_DTYPE_FP16 && d.input_dtype != ONECAT_DTYPE_BF16) ||
      (!d.defer_route_sum && d.output_dtype != ONECAT_DTYPE_FP16 &&
       d.output_dtype != ONECAT_DTYPE_BF16 && d.output_dtype != ONECAT_DTYPE_FP32))
    return invalid("unsupported dtype");
  if (((reinterpret_cast<uintptr_t>(d.workspace) |
        reinterpret_cast<uintptr_t>(d.pool) |
        reinterpret_cast<uintptr_t>(d.output)) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(d.hidden_states) & 7u) != 0u)
    return invalid("workspace, pool and output need 16-byte alignment, input 8");
  if (d.defer_route_sum && d.num_tokens > kDeferTokens)
    return invalid("defer_route_sum supports at most 1024 tokens");

  const int dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  for (int32_t at = 0; at < d.num_tokens; at += kBatchTokens) {
    const OnecatStatus st =
        forward_batch(d, at, std::min(kBatchTokens, d.num_tokens - at), dev, cu);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}
