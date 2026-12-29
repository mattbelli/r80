// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L1 Ampere SM80 Collectives:
//   1. Chip One P2P=0 HostShmAllreduce (oneshot / twoshot / twoshot_dma) with
//      128B cacheline-padded system barriers and fixed-rank FP32 round-once
//      accumulation in BF16 / FP16 / FP32 (zero FP32-cast PCIe doubling).
//   2. PCIe TP=3 P2P=1 1-RTT LL AllReduce & RingFID_FP32 cut-through ring.
//   3. Native BF16 P2P AllReduce (LL 1-RTT, oneshot, multi-chunk RS+AG) for
//      W in {2, 3, 4, 8} with exact rank-ordered FP32 accumulation rounded once.
//
// SILICON HYGIENE: Zero Torch/Python, zero getenv(), max_lmem == 0B, <= 64 regs.
#include "comm/nvlink_comm_common.cuh"

#include <cuda_bf16.h>

namespace onecat::comm {

namespace {

// Static single-buffered DMA staging offset inside stage_in[0][r] (16 MiB
// total; [15 MiB..15.5 MiB) reserved for CUDA-Graph-capturable D2H DMA).
// Deliberately single-buffered (NOT parity-indexed by `slot`): a captured
// cudaMemcpyAsync graph node bakes one fixed destination address and cannot
// read device-side `local_gen`. Single-buffering is provably race-free because
// twoshot's second barrier (`gather_flags[slot]`) completes only after every
// peer has finished its Phase 2 reduce (the only consumer of the DMA buffer),
// strictly ordering all reads before any rank can launch the next D2H DMA.
inline constexpr size_t kHostShmDmaOffset = 15u * 1024u * 1024u;
inline constexpr size_t kHostShmMaxBytes = 512u * 1024u;
inline constexpr size_t kHostShmOneShotBytes = 64u * 1024u;
inline constexpr size_t kHostShmTwoShotBytes = 256u * 1024u;
inline constexpr int32_t kHostShmThreads = 1024;
// 128-byte stride (32 uint32s) between per-rank barrier flags to eliminate
// PCIe root-complex cacheline false sharing across ranks.
inline constexpr size_t kHostShmFlagStrideU32 = 32u;

// ============================================================================
// BF16 <-> FP32 Vectorized Helpers (Zero Spill, Exact Round-Once)
// ============================================================================

static __device__ __forceinline__ float bf16_u16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_u16_rn(float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const uint16_t*>(&b);
}

static __device__ __forceinline__ void unpack_bf16_u4_to_f8(
    uint4 v, float& a0, float& a1, float& a2, float& a3, float& a4, float& a5,
    float& a6, float& a7) {
  a0 = __uint_as_float((v.x & 0xFFFFu) << 16);
  a1 = __uint_as_float(v.x & 0xFFFF0000u);
  a2 = __uint_as_float((v.y & 0xFFFFu) << 16);
  a3 = __uint_as_float(v.y & 0xFFFF0000u);
  a4 = __uint_as_float((v.z & 0xFFFFu) << 16);
  a5 = __uint_as_float(v.z & 0xFFFF0000u);
  a6 = __uint_as_float((v.w & 0xFFFFu) << 16);
  a7 = __uint_as_float(v.w & 0xFFFF0000u);
}

static __device__ __forceinline__ void add_bf16_u4_to_f8(
    uint4 v, float& a0, float& a1, float& a2, float& a3, float& a4, float& a5,
    float& a6, float& a7) {
  a0 += __uint_as_float((v.x & 0xFFFFu) << 16);
  a1 += __uint_as_float(v.x & 0xFFFF0000u);
  a2 += __uint_as_float((v.y & 0xFFFFu) << 16);
  a3 += __uint_as_float(v.y & 0xFFFF0000u);
  a4 += __uint_as_float((v.z & 0xFFFFu) << 16);
  a5 += __uint_as_float(v.z & 0xFFFF0000u);
  a6 += __uint_as_float((v.w & 0xFFFFu) << 16);
  a7 += __uint_as_float(v.w & 0xFFFF0000u);
}

static __device__ __forceinline__ uint4 pack_f8_to_bf16_u4(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6,
    float a7) {
  const __nv_bfloat162 b01 = __floats2bfloat162_rn(a0, a1);
  const __nv_bfloat162 b23 = __floats2bfloat162_rn(a2, a3);
  const __nv_bfloat162 b45 = __floats2bfloat162_rn(a4, a5);
  const __nv_bfloat162 b67 = __floats2bfloat162_rn(a6, a7);
  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&b01);
  out.y = *reinterpret_cast<const uint32_t*>(&b23);
  out.z = *reinterpret_cast<const uint32_t*>(&b45);
  out.w = *reinterpret_cast<const uint32_t*>(&b67);
  return out;
}

// Escape 0xFFFF sentinel in BF16 (0xFFFF is NaN -> canonical 0x7FFF quiet NaN).
static __device__ __forceinline__ uint32_t ll_ar_escape_bf16_u32(uint32_t x) {
  const uint32_t lo = ((x & 0xFFFFu) == 0xFFFFu) ? 0x7FFFu : (x & 0xFFFFu);
  const uint32_t hi = ((x >> 16) == 0xFFFFu) ? 0x7FFFu : (x >> 16);
  return lo | (hi << 16);
}

static __device__ __forceinline__ uint4 ll_ar_escape_bf16_u4(uint4 v) {
  return make_uint4(ll_ar_escape_bf16_u32(v.x), ll_ar_escape_bf16_u32(v.y),
                    ll_ar_escape_bf16_u32(v.z), ll_ar_escape_bf16_u32(v.w));
}

// Generic dtype-parameterized fixed-rank FP32 reduction helpers.
// Mode: 0 = FP32, 1 = FP16, 2 = BF16.
template <int Mode>
static __device__ __forceinline__ uint4 ll_escape_mode(uint4 v) {
  if constexpr (Mode == 2) return ll_ar_escape_bf16_u4(v);
  else if constexpr (Mode == 1) return ll_ar_escape_u4<true>(v);
  else return ll_ar_escape_u4<false>(v);
}

template <int Mode>
static __device__ __forceinline__ uint4 ll_poll_mode(const uint4* addr) {
  return ll_ar_poll_peer<(Mode != 0)>(addr);
}

template <int Mode>
static __device__ __forceinline__ void acc_init_mode(
    uint4 v, float& a0, float& a1, float& a2, float& a3, float& a4, float& a5,
    float& a6, float& a7) {
  if constexpr (Mode == 2) {
    unpack_bf16_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
  } else if constexpr (Mode == 1) {
    unpack_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    a0 = __uint_as_float(v.x);
    a1 = __uint_as_float(v.y);
    a2 = __uint_as_float(v.z);
    a3 = __uint_as_float(v.w);
    a4 = 0.0f; a5 = 0.0f; a6 = 0.0f; a7 = 0.0f;
  }
}

template <int Mode>
static __device__ __forceinline__ void acc_add_mode(
    uint4 v, float& a0, float& a1, float& a2, float& a3, float& a4, float& a5,
    float& a6, float& a7) {
  if constexpr (Mode == 2) {
    add_bf16_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
  } else if constexpr (Mode == 1) {
    add_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    a0 += __uint_as_float(v.x);
    a1 += __uint_as_float(v.y);
    a2 += __uint_as_float(v.z);
    a3 += __uint_as_float(v.w);
  }
}

template <int Mode>
static __device__ __forceinline__ uint4 acc_pack_mode(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6,
    float a7) {
  if constexpr (Mode == 2) {
    return pack_f8_to_bf16_u4(a0, a1, a2, a3, a4, a5, a6, a7);
  } else if constexpr (Mode == 1) {
    return pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    return make_uint4(__float_as_uint(a0), __float_as_uint(a1),
                      __float_as_uint(a2), __float_as_uint(a3));
  }
}

static __device__ __forceinline__ void sm80_nanosleep32() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("nanosleep.u32 32;" ::: "memory");
#endif
}

// Single-CTA 128B-cacheline-padded PCIe/HostShm system barrier.
template <int W>
static __device__ __forceinline__ void host_shm_sys_barrier(
    uint32_t* const flags[kMaxP2PRanks], int self, int world_size,
    uint32_t gen) {
  __syncthreads();
  const int n = (W > 0) ? W : world_size;
  if (threadIdx.x == 0) {
    __threadfence_system();
    const size_t my_off = static_cast<size_t>(self) * kHostShmFlagStrideU32;
    for (int p = 0; p < n; ++p) {
      if (p != self) {
        st_release_sys_u32(flags[p] + my_off, gen);
      }
    }
    uint32_t* const my_flags = flags[self];
    for (int p = 0; p < n; ++p) {
      if (p != self) {
        const uint32_t* p_flag =
            my_flags + static_cast<size_t>(p) * kHostShmFlagStrideU32;
        for (PeerWait wait; static_cast<int32_t>(ld_acquire_sys_u32(p_flag) - gen) < 0; wait.turn()) {
          sm80_nanosleep32();
        }
      }
    }
  }
  __syncthreads();
}

// ============================================================================
// 1. Chip One P2P=0 HostShmAllreduce Kernels (Oneshot / Twoshot / TwoshotDMA)
//
// All three modes accumulate BF16/FP16 inputs in FP32 in canonical rank order
// 0..W-1 and round ONCE to output dtype, avoiding FP32-cast PCIe doubling.
// ============================================================================

template <int W, int Mode>
__global__ __launch_bounds__(kHostShmThreads, 1) void host_shm_oneshot_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ in_v,
    uint4* __restrict__ out_v, int npack, int self, int world_size) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int n = (W > 0) ? W : world_size;
  uint4* const my_stage = static_cast<uint4*>(tbl->stage_in[slot][self]);

  for (int i = static_cast<int>(threadIdx.x); i < npack;
       i += kHostShmThreads) {
    my_stage[i] = in_v[i];
  }
  host_shm_sys_barrier<W>(tbl->ready_flags[slot], self, n, gen);

  for (int i = static_cast<int>(threadIdx.x); i < npack;
       i += kHostShmThreads) {
    float a0, a1, a2, a3, a4, a5, a6, a7;
    for (int r = 0; r < n; ++r) {
      const uint4 v =
          (r == self)
              ? in_v[i]
              : ld_global_cv_v4_u32(
                    static_cast<const uint4*>(tbl->stage_in[slot][r]) + i);
      if (r == 0) acc_init_mode<Mode>(v, a0, a1, a2, a3, a4, a5, a6, a7);
      else acc_add_mode<Mode>(v, a0, a1, a2, a3, a4, a5, a6, a7);
    }
    out_v[i] = acc_pack_mode<Mode>(a0, a1, a2, a3, a4, a5, a6, a7);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *tbl->local_gen = gen;
    __threadfence();
  }
}

template <int W, int Mode, bool UseDmaBuf>
__global__ __launch_bounds__(kHostShmThreads, 1) void host_shm_twoshot_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ in_v,
    uint4* __restrict__ out_v, int npack, int self, int world_size) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int n = (W > 0) ? W : world_size;

  const int chunk = (npack + n - 1) / n;
  const int my_start = min(self * chunk, npack);
  const int my_end = min(my_start + chunk, npack);

  if constexpr (!UseDmaBuf) {
    // Publish all peers' slices (skip own slice — read locally from in_v).
    uint4* const my_stage = static_cast<uint4*>(tbl->stage_in[slot][self]);
    for (int i = static_cast<int>(threadIdx.x); i < npack;
         i += kHostShmThreads) {
      if (i < my_start || i >= my_end) {
        my_stage[i] = in_v[i];
      }
    }
  }
  host_shm_sys_barrier<W>(tbl->ready_flags[slot], self, n, gen);

  // Reduce own owned chunk [my_start, my_end) in canonical rank order 0..W-1.
  uint4* const my_gather = static_cast<uint4*>(tbl->stage_out[slot][self]);
  for (int i = my_start + static_cast<int>(threadIdx.x); i < my_end;
       i += kHostShmThreads) {
    float a0, a1, a2, a3, a4, a5, a6, a7;
    for (int r = 0; r < n; ++r) {
      const uint4* src_r =
          UseDmaBuf
              ? reinterpret_cast<const uint4*>(
                    static_cast<const uint8_t*>(tbl->stage_in[0][r]) +
                    kHostShmDmaOffset)
              : static_cast<const uint4*>(tbl->stage_in[slot][r]);
      const uint4 v = (r == self) ? in_v[i] : ld_global_cv_v4_u32(src_r + i);
      if (r == 0) acc_init_mode<Mode>(v, a0, a1, a2, a3, a4, a5, a6, a7);
      else acc_add_mode<Mode>(v, a0, a1, a2, a3, a4, a5, a6, a7);
    }
    const uint4 res = acc_pack_mode<Mode>(a0, a1, a2, a3, a4, a5, a6, a7);
    my_gather[i - my_start] = res;
    out_v[i] = res;
  }

  host_shm_sys_barrier<W>(tbl->gather_flags[slot], self, n, gen);

  // Copy peers' reduced chunks from shared host-mapped gather buffers.
  for (int r = 0; r < n; ++r) {
    if (r == self) continue;
    const int r_start = min(r * chunk, npack);
    const int r_end = min(r_start + chunk, npack);
    const uint4* peer_gather =
        static_cast<const uint4*>(tbl->stage_out[slot][r]);
    for (int i = r_start + static_cast<int>(threadIdx.x); i < r_end;
         i += kHostShmThreads) {
      out_v[i] = ld_global_cv_v4_u32(peer_gather + (i - r_start));
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    *tbl->local_gen = gen;
    __threadfence();
  }
}

// ============================================================================
// 2. Native SM80 3-Rank Cut-Through Neighbor Ring (Zero 2-to-1 PCIe Incast)
//    + 1-RTT LL AllReduce for W in {2, 4} & BF16/FP16/FP32
// ============================================================================
// Reuses existing tbl->ll_ar_buf[0][r] (3 * 2 MiB = 3 stages of 131,072 uint4s,
// pre-filled with 0xFFFFFFFF) and tbl->ll_ar_counter[0..4] (zero-initialized):
//   ep[0] = stage (0..2), ep[1] = arrived_ctas, ep[2..4] = dirty_packs[0..2].
// Mode: 0 = FP32 (4 slots/stage), 1 = FP16, 2 = BF16.
// Fast4Slot == false (FP16/BF16): 5 slots/stage, exact FP32 hop-1 rounded ONCE.
// Fast4Slot == true  (FP16/BF16): 4 slots/stage, 20% less wire traffic (MoE).
// InFp32 == true (Mode == 1 only): `in_v` points to FP32 (2x float4 per pack),
// fusing FP32->FP16 cast into Hop 0 and keeping local FP32 precision on Hops 1-2.
template <int Mode, bool Fast4Slot, bool InFp32 = false>
__global__ __launch_bounds__(kRing3Threads, 1) void ring3_allreduce_sm80_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ in_v,
    uint4* __restrict__ out_v, int npack, int self) {
  static_assert(!InFp32 || Mode == 1, "InFp32 is only valid for FP16 output");
  const int tid = static_cast<int>(blockIdx.x) * kRing3Threads +
                  static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * kRing3Threads;

  uint32_t* const ep = tbl->ll_ar_counter;
  const uint32_t stage = ld_global_cv_u32(ep + 0u);
  const uint32_t dirty_stage = (stage == 0u) ? 2u : (stage - 1u);
  const int dirty_size =
      static_cast<int>(ld_global_cv_u32(ep + 2u + dirty_stage));
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(ep + 1u, 1u);
  }

  const int next = (self == 2) ? 0 : (self + 1);
  const int prev = (self == 0) ? 2 : (self - 1);
  const int part = npack / 3;
  const int L = npack - 2 * part;
  const int c0 = prev;
  const int c1 = next;
  const int c2 = self;
  const int len0 = (c0 == 2) ? L : part;
  const int len1 = (c1 == 2) ? L : part;
  const int len2 = (c2 == 2) ? L : part;

  uint4* const dst_next =
      tbl->ll_ar_buf[0][next] + static_cast<size_t>(stage) * kRing3StagePacks;
  uint4* const self_base = tbl->ll_ar_buf[0][self];
  const uint4* const cur =
      self_base + static_cast<size_t>(stage) * kRing3StagePacks;

  const auto* in_f4 = reinterpret_cast<const float4*>(in_v);
  auto load_in_pack = [&](int idx) -> uint4 {
    if constexpr (InFp32) {
      const float4 f0 = in_f4[static_cast<size_t>(idx) * 2u + 0u];
      const float4 f1 = in_f4[static_cast<size_t>(idx) * 2u + 1u];
      return pack_f8_to_u4(f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w);
    } else {
      return in_v[idx];
    }
  };
  auto add_in_f8 = [&](int idx, float& a0, float& a1, float& a2, float& a3,
                       float& a4, float& a5, float& a6, float& a7) {
    if constexpr (InFp32) {
      const float4 f0 = in_f4[static_cast<size_t>(idx) * 2u + 0u];
      const float4 f1 = in_f4[static_cast<size_t>(idx) * 2u + 1u];
      a0 += f0.x; a1 += f0.y; a2 += f0.z; a3 += f0.w;
      a4 += f1.x; a5 += f1.y; a6 += f1.z; a7 += f1.w;
    } else {
      acc_add_mode<Mode>(in_v[idx], a0, a1, a2, a3, a4, a5, a6, a7);
    }
  };

  // Hop 0: push chunk c0 = prev to next's slot 0.
  for (int i = tid; i < len0; i += stride) {
    st_volatile_v4_u32(dst_next + i,
                       ll_escape_mode<Mode>(load_in_pack(c0 * part + i)));
  }

  // Clean previous dirty stage while Hop 0 is in flight.
  uint4* const dirty_base =
      self_base + static_cast<size_t>(dirty_stage) * kRing3StagePacks;
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  for (int idx = tid; idx < dirty_size; idx += stride) {
    st_cg_v4_u32(dirty_base + idx, kEmpty);
  }

  if constexpr (Mode == 0) {
    // FP32: 4-slot cut-through ring.
    for (int i = tid; i < len1; i += stride) {
      const uint4 pa = ll_ar_poll_peer<false>(cur + i);
      const uint4 pb = in_v[c1 * part + i];
      const uint4 red = make_uint4(
          __float_as_uint(__uint_as_float(pa.x) + __uint_as_float(pb.x)),
          __float_as_uint(__uint_as_float(pa.y) + __uint_as_float(pb.y)),
          __float_as_uint(__uint_as_float(pa.z) + __uint_as_float(pb.z)),
          __float_as_uint(__uint_as_float(pa.w) + __uint_as_float(pb.w)));
      st_volatile_v4_u32(dst_next + L + i, ll_ar_escape_u4<false>(red));
    }
    for (int i = tid; i < len2; i += stride) {
      const uint4 pa = ll_ar_poll_peer<false>(cur + L + i);
      const uint4 pb = in_v[c2 * part + i];
      const uint4 red = ll_ar_escape_u4<false>(make_uint4(
          __float_as_uint(__uint_as_float(pa.x) + __uint_as_float(pb.x)),
          __float_as_uint(__uint_as_float(pa.y) + __uint_as_float(pb.y)),
          __float_as_uint(__uint_as_float(pa.z) + __uint_as_float(pb.z)),
          __float_as_uint(__uint_as_float(pa.w) + __uint_as_float(pb.w))));
      out_v[c2 * part + i] = red;
      st_volatile_v4_u32(dst_next + 2 * L + i, red);
    }
    for (int i = tid; i < len0; i += stride) {
      const uint4 v = ll_ar_poll_peer<false>(cur + 2 * L + i);
      out_v[c0 * part + i] = v;
      st_volatile_v4_u32(dst_next + 3 * L + i, v);
    }
    for (int i = tid; i < len1; i += stride) {
      out_v[c1 * part + i] = ll_ar_poll_peer<false>(cur + 3 * L + i);
    }
  } else if constexpr (Fast4Slot) {
    // FP16 / BF16: 4-slot fast cut-through ring (hop 1 carries 16-bit pair sums).
    for (int i = tid; i < len1; i += stride) {
      const uint4 pa = ll_poll_mode<Mode>(cur + i);
      float a0, a1, a2, a3, a4, a5, a6, a7;
      acc_init_mode<Mode>(pa, a0, a1, a2, a3, a4, a5, a6, a7);
      add_in_f8(c1 * part + i, a0, a1, a2, a3, a4, a5, a6, a7);
      const uint4 red = ll_escape_mode<Mode>(
          acc_pack_mode<Mode>(a0, a1, a2, a3, a4, a5, a6, a7));
      st_volatile_v4_u32(dst_next + L + i, red);
    }
    for (int i = tid; i < len2; i += stride) {
      const uint4 pa = ll_poll_mode<Mode>(cur + L + i);
      float a0, a1, a2, a3, a4, a5, a6, a7;
      acc_init_mode<Mode>(pa, a0, a1, a2, a3, a4, a5, a6, a7);
      add_in_f8(c2 * part + i, a0, a1, a2, a3, a4, a5, a6, a7);
      const uint4 red = ll_escape_mode<Mode>(
          acc_pack_mode<Mode>(a0, a1, a2, a3, a4, a5, a6, a7));
      out_v[c2 * part + i] = red;
      st_volatile_v4_u32(dst_next + 2 * L + i, red);
    }
    for (int i = tid; i < len0; i += stride) {
      const uint4 v = ll_poll_mode<Mode>(cur + 2 * L + i);
      out_v[c0 * part + i] = v;
      st_volatile_v4_u32(dst_next + 3 * L + i, v);
    }
    for (int i = tid; i < len1; i += stride) {
      out_v[c1 * part + i] = ll_poll_mode<Mode>(cur + 3 * L + i);
    }
  } else {
    // FP16 / BF16: 5-slot exact round-once ring (hop 1 carries FP32 pair sums).
    for (int i = tid; i < len1; i += stride) {
      const uint4 pa = ll_poll_mode<Mode>(cur + i);
      float a0, a1, a2, a3, a4, a5, a6, a7;
      acc_init_mode<Mode>(pa, a0, a1, a2, a3, a4, a5, a6, a7);
      add_in_f8(c1 * part + i, a0, a1, a2, a3, a4, a5, a6, a7);
      const uint4 lo = make_uint4(__float_as_uint(a0), __float_as_uint(a1),
                                  __float_as_uint(a2), __float_as_uint(a3));
      const uint4 hi = make_uint4(__float_as_uint(a4), __float_as_uint(a5),
                                  __float_as_uint(a6), __float_as_uint(a7));
      st_volatile_v4_u32(dst_next + L + i, ll_ar_escape_u4<false>(lo));
      st_volatile_v4_u32(dst_next + 2 * L + i, ll_ar_escape_u4<false>(hi));
    }
    for (int i = tid; i < len2; i += stride) {
      const uint4 lo = ll_ar_poll_peer<false>(cur + L + i);
      const uint4 hi = ll_ar_poll_peer<false>(cur + 2 * L + i);
      float a0 = __uint_as_float(lo.x);
      float a1 = __uint_as_float(lo.y);
      float a2 = __uint_as_float(lo.z);
      float a3 = __uint_as_float(lo.w);
      float a4 = __uint_as_float(hi.x);
      float a5 = __uint_as_float(hi.y);
      float a6 = __uint_as_float(hi.z);
      float a7 = __uint_as_float(hi.w);
      add_in_f8(c2 * part + i, a0, a1, a2, a3, a4, a5, a6, a7);
      const uint4 red = ll_escape_mode<Mode>(
          acc_pack_mode<Mode>(a0, a1, a2, a3, a4, a5, a6, a7));
      out_v[c2 * part + i] = red;
      st_volatile_v4_u32(dst_next + 3 * L + i, red);
    }
    for (int i = tid; i < len0; i += stride) {
      const uint4 v = ll_poll_mode<Mode>(cur + 3 * L + i);
      out_v[c0 * part + i] = v;
      st_volatile_v4_u32(dst_next + 4 * L + i, v);
    }
    for (int i = tid; i < len1; i += stride) {
      out_v[c1 * part + i] = ll_poll_mode<Mode>(cur + 4 * L + i);
    }
  }

  if (tid == 0) {
    // Blocks that start late still have to read the number of this stage.
    wait_for_all_blocks(ep + 1u);
    ep[2u + stage] = static_cast<uint32_t>(((Mode == 0 || Fast4Slot) ? 4 : 5) * L);
    ep[1u] = 0u;
    ep[0u] = (stage == 2u) ? 0u : (stage + 1u);
    __threadfence();
  }
}

__global__ __launch_bounds__(256, 4) void cast_fp32_to_fp16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, size_t count) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t vec8 = count >> 3;
  const bool a16 = (((reinterpret_cast<uintptr_t>(src) |
                      reinterpret_cast<uintptr_t>(dst)) &
                     15u) == 0u);
  if (a16) {
    const auto* src_f4 = reinterpret_cast<const float4*>(src);
    auto* dst_u4 = reinterpret_cast<uint4*>(dst);
    for (size_t i = tid; i < vec8; i += stride) {
      const float4 a = src_f4[i * 2u + 0u];
      const float4 b = src_f4[i * 2u + 1u];
      dst_u4[i] = pack_f8_to_u4(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    }
    for (size_t i = (vec8 << 3) + tid; i < count; i += stride) {
      dst[i] = __float2half_rn(src[i]);
    }
  } else {
    for (size_t i = tid; i < count; i += stride) {
      dst[i] = __float2half_rn(src[i]);
    }
  }
}

// ============================================================================
// 2b. Copy-Engine DMA Ring AllReduce for Large P2P Messages (> 512 KiB)
//     Uses hardware PCIe/NVLink Copy-Engine DMA (`cudaMemcpyPeerAsync`) with
//     1-thread system-scope monotonic flag kernels + vectorized FP32-accum add.
//     Zero extra VRAM (reuses P2PGroup stage_in[0/1] + stage_out[0/1]).
// ============================================================================

__global__ __launch_bounds__(32, 1) void ce_ring_set_flag_kernel(
    uint32_t* __restrict__ flag_ptr, uint32_t epoch) {
  if (threadIdx.x == 0) {
    st_release_sys_u32(flag_ptr, epoch);
  }
}

__global__ __launch_bounds__(32, 1) void ce_ring_wait_flag_kernel(
    const uint32_t* __restrict__ flag_ptr, uint32_t epoch) {
  if (threadIdx.x == 0) {
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    uint32_t iter = 0u;
    while (static_cast<int32_t>(ld_acquire_sys_u32(flag_ptr) - epoch) < 0) {
      if ((++iter & 0xFFFFu) == 0u) {
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - t0 > 60000000000ULL) {
          __trap();
        }
      }
    }
  }
}

__global__ __launch_bounds__(32, 1) void ce_ring_wait2_flag_kernel(
    const uint32_t* __restrict__ f0, const uint32_t* __restrict__ f1,
    uint32_t epoch) {
  if (threadIdx.x == 0) {
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    uint32_t iter = 0u;
    while (static_cast<int32_t>(ld_acquire_sys_u32(f0) - epoch) < 0 ||
           static_cast<int32_t>(ld_acquire_sys_u32(f1) - epoch) < 0) {
      if ((++iter & 0xFFFFu) == 0u) {
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - t0 > 60000000000ULL) {
          __trap();
        }
      }
    }
  }
}

template <int Mode>
__global__ __launch_bounds__(256, 4) void ce_ring_sum3_vec16_kernel(
    uint4* __restrict__ dst, const uint4* __restrict__ a,
    const uint4* __restrict__ b, const uint4* __restrict__ c, size_t npack) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < npack; i += stride) {
    float f0, f1, f2, f3, f4, f5, f6, f7;
    acc_init_mode<Mode>(a[i], f0, f1, f2, f3, f4, f5, f6, f7);
    acc_add_mode<Mode>(b[i], f0, f1, f2, f3, f4, f5, f6, f7);
    acc_add_mode<Mode>(c[i], f0, f1, f2, f3, f4, f5, f6, f7);
    dst[i] = acc_pack_mode<Mode>(f0, f1, f2, f3, f4, f5, f6, f7);
  }
}

template <int Mode>
__global__ __launch_bounds__(256, 4) void ce_ring_add_vec16_kernel(
    uint4* __restrict__ dst, const uint4* __restrict__ a,
    const uint4* __restrict__ b, size_t npack) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < npack; i += stride) {
    float f0, f1, f2, f3, f4, f5, f6, f7;
    acc_init_mode<Mode>(a[i], f0, f1, f2, f3, f4, f5, f6, f7);
    acc_add_mode<Mode>(b[i], f0, f1, f2, f3, f4, f5, f6, f7);
    dst[i] = acc_pack_mode<Mode>(f0, f1, f2, f3, f4, f5, f6, f7);
  }
}

OnecatStatus launch_sm80_ce_ring_allreduce(
    P2PGroup& g, int self, const void* send_buf, void* recv_buf,
    size_t total_bytes, OnecatDtype dtype, cudaStream_t cu_stream) {
  const int W = g.world_size;
  const auto* in_base = static_cast<const uint8_t*>(send_buf);
  auto* out_base = static_cast<uint8_t*>(recv_buf);
  const size_t total_packs = total_bytes >> 4;

  // TP=3 fast 2-phase Copy-Engine Owner-Sum (canonical rank-order FP32
  // round-once, 3 barriers instead of 5, back-to-back DMA pipelining).
  if (W == 3) {
    const int p0 = (self + 1 == 3) ? 0 : (self + 1);
    const int p1 = (self == 0) ? 2 : (self - 1);
    const size_t max_chunk_packs = (kStageSlotBytes >> 4) * 3u;
    for (size_t off_p = 0; off_p < total_packs; off_p += max_chunk_packs) {
      const size_t chunk_p =
          std::min<size_t>(total_packs - off_p, max_chunk_packs);
      const size_t base_p = chunk_p / 3u;
      const size_t extra_p = chunk_p % 3u;
      size_t s_off[3] = {}, s_bytes[3] = {}, s_packs[3] = {};
      size_t cur_b = 0;
      for (int j = 0; j < 3; ++j) {
        s_packs[j] = base_p + (static_cast<size_t>(j) < extra_p ? 1u : 0u);
        s_bytes[j] = s_packs[j] << 4;
        s_off[j] = cur_b;
        cur_b += s_bytes[j];
      }

      uint32_t epoch = ++g.ce_epoch[self];
      if (epoch == 0u) epoch = ++g.ce_epoch[self];
      // Ready handshake: self is slot 1 on p0, slot 0 on p1.
      ce_ring_set_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[p0] + 7u * kCeRingFlagStrideU32, epoch);
      ce_ring_set_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[p1] + 6u * kCeRingFlagStrideU32, epoch);
      ce_ring_wait2_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[self] + 6u * kCeRingFlagStrideU32,
          g.ce_flags[self] + 7u * kCeRingFlagStrideU32, epoch);

      const uint8_t* c_in = in_base + (off_p << 4);
      uint8_t* c_out = out_base + (off_p << 4);

      // Phase 1 (Reduce-Scatter): issue both peer DMAs back-to-back.
      if (s_bytes[p0] > 0u) {
        ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(
            g.stage_in[1][p0], g.device_ids[p0], c_in + s_off[p0],
            g.device_ids[self], s_bytes[p0], cu_stream));
      }
      ce_ring_set_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[p0] + 1u * kCeRingFlagStrideU32, epoch);
      if (s_bytes[p1] > 0u) {
        ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(
            g.stage_in[0][p1], g.device_ids[p1], c_in + s_off[p1],
            g.device_ids[self], s_bytes[p1], cu_stream));
      }
      ce_ring_set_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[p1] + 0u * kCeRingFlagStrideU32, epoch);
      ce_ring_wait2_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[self] + 0u * kCeRingFlagStrideU32,
          g.ce_flags[self] + 1u * kCeRingFlagStrideU32, epoch);

      if (s_packs[self] > 0u) {
        const auto* r_self =
            reinterpret_cast<const uint4*>(c_in + s_off[self]);
        const auto* r_p0 = static_cast<const uint4*>(g.stage_in[0][self]);
        const auto* r_p1 = static_cast<const uint4*>(g.stage_in[1][self]);
        const uint4* part0 = (self == 0) ? r_self : ((self == 1) ? r_p1 : r_p0);
        const uint4* part1 = (self == 0) ? r_p0 : ((self == 1) ? r_self : r_p1);
        const uint4* part2 = (self == 0) ? r_p1 : ((self == 1) ? r_p0 : r_self);
        auto* dst_v = reinterpret_cast<uint4*>(c_out + s_off[self]);
        const int blocks = static_cast<int>(std::min<size_t>(
            std::max<size_t>(1u, (s_packs[self] + 255u) / 256u), 1024u));
        if (dtype == ONECAT_DTYPE_FP16) {
          ce_ring_sum3_vec16_kernel<1><<<blocks, 256, 0, cu_stream>>>(
              dst_v, part0, part1, part2, s_packs[self]);
        } else if (dtype == ONECAT_DTYPE_BF16) {
          ce_ring_sum3_vec16_kernel<2><<<blocks, 256, 0, cu_stream>>>(
              dst_v, part0, part1, part2, s_packs[self]);
        } else {
          ce_ring_sum3_vec16_kernel<0><<<blocks, 256, 0, cu_stream>>>(
              dst_v, part0, part1, part2, s_packs[self]);
        }
      }

      // Phase 2 (All-Gather): broadcast reduced owned shard to both peers.
      if (s_bytes[self] > 0u) {
        ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(
            g.stage_out[1][p0], g.device_ids[p0], c_out + s_off[self],
            g.device_ids[self], s_bytes[self], cu_stream));
      }
      ce_ring_set_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[p0] + 3u * kCeRingFlagStrideU32, epoch);
      if (s_bytes[self] > 0u) {
        ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(
            g.stage_out[0][p1], g.device_ids[p1], c_out + s_off[self],
            g.device_ids[self], s_bytes[self], cu_stream));
      }
      ce_ring_set_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[p1] + 2u * kCeRingFlagStrideU32, epoch);
      ce_ring_wait2_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[self] + 2u * kCeRingFlagStrideU32,
          g.ce_flags[self] + 3u * kCeRingFlagStrideU32, epoch);

      if (s_bytes[p0] > 0u) {
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(c_out + s_off[p0],
                                          g.stage_out[0][self], s_bytes[p0],
                                          cudaMemcpyDeviceToDevice, cu_stream));
      }
      if (s_bytes[p1] > 0u) {
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(c_out + s_off[p1],
                                          g.stage_out[1][self], s_bytes[p1],
                                          cudaMemcpyDeviceToDevice, cu_stream));
      }
      ONECAT_CUDA_CHECK(cudaGetLastError());
    }
    return ONECAT_OK;
  }

  const int nxt = (self + 1 == W) ? 0 : (self + 1);
  const int prv = (self == 0) ? (W - 1) : (self - 1);
  const int steps = 2 * (W - 1);
  const int ready_slot = steps;
  const size_t slot_cap = (W == 4) ? (kStageSlotBytes / 2u) : kStageSlotBytes;
  const size_t max_chunk_packs = (slot_cap >> 4) * static_cast<size_t>(W);

  auto slot_ptr = [&](int rank, int k) -> void* {
    if (W == 4) {
      void* base = (k < 2) ? g.stage_in[0][rank]
                           : ((k < 4) ? g.stage_in[1][rank]
                                      : g.stage_out[0][rank]);
      return static_cast<uint8_t*>(base) +
             static_cast<size_t>(k & 1) * slot_cap;
    }
    if (k == 0) return g.stage_in[0][rank];
    if (k == 1) return g.stage_in[1][rank];
    if (k == 2) return g.stage_out[0][rank];
    return g.stage_out[1][rank];
  };

  for (size_t off_p = 0; off_p < total_packs; off_p += max_chunk_packs) {
    const size_t chunk_p =
        std::min<size_t>(total_packs - off_p, max_chunk_packs);
    const size_t base_p = chunk_p / static_cast<size_t>(W);
    const size_t extra_p = chunk_p % static_cast<size_t>(W);
    size_t s_off[4] = {}, s_bytes[4] = {}, s_packs[4] = {};
    size_t cur_b = 0;
    for (int j = 0; j < W; ++j) {
      s_packs[j] = base_p + (static_cast<size_t>(j) < extra_p ? 1u : 0u);
      s_bytes[j] = s_packs[j] << 4;
      s_off[j] = cur_b;
      cur_b += s_bytes[j];
    }

    uint32_t epoch = ++g.ce_epoch[self];
    if (epoch == 0u) epoch = ++g.ce_epoch[self];
    ce_ring_set_flag_kernel<<<1, 32, 0, cu_stream>>>(
        g.ce_flags[prv] + ready_slot * kCeRingFlagStrideU32, epoch);
    ce_ring_wait_flag_kernel<<<1, 32, 0, cu_stream>>>(
        g.ce_flags[self] + ready_slot * kCeRingFlagStrideU32, epoch);

    const uint8_t* c_in = in_base + (off_p << 4);
    uint8_t* c_out = out_base + (off_p << 4);
    for (int k = 0; k < steps; ++k) {
      const bool is_reduce = (k < W - 1);
      int send_j = 0, recv_j = 0;
      if (is_reduce) {
        send_j = (self - k + W * 2) % W;
        recv_j = (self - k - 1 + W * 2) % W;
      } else {
        const int j = k - (W - 1);
        send_j = (self + 1 - j + W * 2) % W;
        recv_j = (self - j + W * 2) % W;
      }
      const uint8_t* src_p = (k == 0 ? c_in : c_out) + s_off[send_j];
      if (s_bytes[send_j] > 0u) {
        ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(
            slot_ptr(nxt, k), g.device_ids[nxt], src_p, g.device_ids[self],
            s_bytes[send_j], cu_stream));
      }
      ce_ring_set_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[nxt] + static_cast<size_t>(k) * kCeRingFlagStrideU32,
          epoch);
      ce_ring_wait_flag_kernel<<<1, 32, 0, cu_stream>>>(
          g.ce_flags[self] + static_cast<size_t>(k) * kCeRingFlagStrideU32,
          epoch);

      void* my_slot = slot_ptr(self, k);
      if (s_packs[recv_j] > 0u) {
        if (is_reduce) {
          const int blocks = static_cast<int>(std::min<size_t>(
              std::max<size_t>(1u, (s_packs[recv_j] + 255u) / 256u), 1024u));
          auto* dst_v = reinterpret_cast<uint4*>(c_out + s_off[recv_j]);
          const auto* a_v = reinterpret_cast<const uint4*>(c_in + s_off[recv_j]);
          const auto* b_v = static_cast<const uint4*>(my_slot);
          if (dtype == ONECAT_DTYPE_FP16) {
            ce_ring_add_vec16_kernel<1><<<blocks, 256, 0, cu_stream>>>(
                dst_v, a_v, b_v, s_packs[recv_j]);
          } else if (dtype == ONECAT_DTYPE_BF16) {
            ce_ring_add_vec16_kernel<2><<<blocks, 256, 0, cu_stream>>>(
                dst_v, a_v, b_v, s_packs[recv_j]);
          } else {
            ce_ring_add_vec16_kernel<0><<<blocks, 256, 0, cu_stream>>>(
                dst_v, a_v, b_v, s_packs[recv_j]);
          }
        } else {
          ONECAT_CUDA_CHECK(cudaMemcpyAsync(c_out + s_off[recv_j], my_slot,
                                            s_bytes[recv_j],
                                            cudaMemcpyDeviceToDevice,
                                            cu_stream));
        }
      }
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

template <int WORLD_SIZE, int Mode>
__global__ __launch_bounds__(kLlArThreads, 4) void p2p_ll_allreduce_sm80_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ in_v,
    uint4* __restrict__ out_v, int npack, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 3 || WORLD_SIZE == 4);
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + blockIdx.x) & 1u;
  const int first = static_cast<int>(blockIdx.x) * kLlArThreads +
                    static_cast<int>(threadIdx.x);
  constexpr int stride = kLlArBlocks * kLlArThreads;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  const int p1 = (self + 1 < WORLD_SIZE) ? (self + 1) : (self + 1 - WORLD_SIZE);
  const int p2 = (WORLD_SIZE >= 3)
                     ? ((self + 2 < WORLD_SIZE) ? (self + 2)
                                                : (self + 2 - WORLD_SIZE))
                     : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;
  const size_t blk_off = static_cast<size_t>(blockIdx.x) * kLlArBlockStrideU4;
  uint4* const tx1 =
      tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4;
  uint4* const tx2 = (WORLD_SIZE >= 3)
                         ? (tbl->ll_ar_buf[parity][p2] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;
  uint4* const tx3 = (WORLD_SIZE == 4)
                         ? (tbl->ll_ar_buf[parity][p3] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;

  if (static_cast<int>(blockIdx.x) * kLlArThreads >= npack) {
    if (threadIdx.x == 0) {
      const size_t s_off = blk_off + kLlArSentinelSlot;
      const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
      st_volatile_v4_u32(tx1 + s_off, zero_v);
      if constexpr (WORLD_SIZE >= 3) st_volatile_v4_u32(tx2 + s_off, zero_v);
      if constexpr (WORLD_SIZE == 4) st_volatile_v4_u32(tx3 + s_off, zero_v);
      (void)ll_poll_mode<Mode>(mine + static_cast<size_t>(p1) * kChanU4 + s_off);
      st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + s_off,
                         kEmpty);
      if constexpr (WORLD_SIZE >= 3) {
        (void)ll_poll_mode<Mode>(mine + static_cast<size_t>(p2) * kChanU4 +
                                 s_off);
        st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + s_off,
                           kEmpty);
      }
      if constexpr (WORLD_SIZE == 4) {
        (void)ll_poll_mode<Mode>(mine + static_cast<size_t>(p3) * kChanU4 +
                                 s_off);
        st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + s_off,
                           kEmpty);
      }
    }
  } else {
    size_t loc = blk_off + static_cast<size_t>(threadIdx.x);
    for (int p = first; p < npack; p += stride, loc += kLlArThreads) {
      const uint4 own_v = ll_escape_mode<Mode>(in_v[p]);
      st_volatile_v4_u32(tx1 + loc, own_v);
      if constexpr (WORLD_SIZE >= 3) st_volatile_v4_u32(tx2 + loc, own_v);
      if constexpr (WORLD_SIZE == 4) st_volatile_v4_u32(tx3 + loc, own_v);

      float a0, a1, a2, a3, a4, a5, a6, a7;
#pragma unroll
      for (int r = 0; r < WORLD_SIZE; ++r) {
        const uint4 rv =
            (r == self)
                ? own_v
                : ll_poll_mode<Mode>(mine + static_cast<size_t>(r) * kChanU4 +
                                     loc);
        if (r == 0) acc_init_mode<Mode>(rv, a0, a1, a2, a3, a4, a5, a6, a7);
        else acc_add_mode<Mode>(rv, a0, a1, a2, a3, a4, a5, a6, a7);
      }
      out_v[p] = acc_pack_mode<Mode>(a0, a1, a2, a3, a4, a5, a6, a7);
      st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc, kEmpty);
      if constexpr (WORLD_SIZE >= 3) {
        st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc,
                           kEmpty);
      }
      if constexpr (WORLD_SIZE == 4) {
        st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc,
                           kEmpty);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    tbl->ll_ar_counter[blockIdx.x] = parity ^ 1u;
  }
}

// ============================================================================
// 3. Native BF16 Oneshot & Multi-Chunk RS+AG AllReduce (Arbitrary W & Size)
// ============================================================================

template <int WORLD_SIZE, bool VEC16>
__global__ __launch_bounds__(256, 4) void p2p_allreduce_oneshot_bf16_kernel(
    const P2PDevTable* __restrict__ tbl, const uint16_t* __restrict__ send_buf,
    uint16_t* __restrict__ recv_buf, size_t count, int self, int world_size) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  if constexpr (VEC16) {
    const size_t vec_count = count >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(send_buf);
    uint4* self_stage_v = static_cast<uint4*>(tbl->stage_in[slot][self]);
    for (size_t i = tid; i < vec_count; i += stride) self_stage_v[i] = src_v[i];
    const size_t tail_base = vec_count << 3;
    uint16_t* self_stage_s = static_cast<uint16_t*>(tbl->stage_in[slot][self]);
    for (size_t i = tail_base + tid; i < count; i += stride)
      self_stage_s[i] = send_buf[i];

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, W, gen);

    uint4* dst_v = reinterpret_cast<uint4*>(recv_buf);
    for (size_t i = tid; i < vec_count; i += stride) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      for (int p = 0; p < W; ++p) {
        const uint4* ptr = static_cast<const uint4*>(tbl->stage_in[slot][p]);
        const uint4 v = (p == self) ? src_v[i] : ld_global_cv_v4_u32(ptr + i);
        if (p == 0) unpack_bf16_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
        else add_bf16_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
      }
      dst_v[i] = pack_f8_to_bf16_u4(a0, a1, a2, a3, a4, a5, a6, a7);
    }
    for (size_t i = tail_base + tid; i < count; i += stride) {
      float acc = 0.0f;
      for (int p = 0; p < W; ++p) {
        const uint16_t* ptr =
            static_cast<const uint16_t*>(tbl->stage_in[slot][p]);
        const uint16_t raw = (p == self) ? send_buf[i] : ld_global_cv_u16(ptr + i);
        acc += bf16_u16_to_f32(raw);
      }
      recv_buf[i] = f32_to_bf16_u16_rn(acc);
    }
  } else {
    uint16_t* self_stage_s = static_cast<uint16_t*>(tbl->stage_in[slot][self]);
    for (size_t i = tid; i < count; i += stride) self_stage_s[i] = send_buf[i];
    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, W, gen);
    for (size_t i = tid; i < count; i += stride) {
      float acc = 0.0f;
      for (int p = 0; p < W; ++p) {
        const uint16_t* ptr =
            static_cast<const uint16_t*>(tbl->stage_in[slot][p]);
        const uint16_t raw = (p == self) ? send_buf[i] : ld_global_cv_u16(ptr + i);
        acc += bf16_u16_to_f32(raw);
      }
      recv_buf[i] = f32_to_bf16_u16_rn(acc);
    }
  }
  p2p_commit_generation(tbl, gen);
}

template <int WORLD_SIZE>
__global__ __launch_bounds__(256, 4) void p2p_allreduce_rs_ag_bf16_kernel(
    const P2PDevTable* __restrict__ tbl, const uint16_t* __restrict__ send_buf,
    uint16_t* __restrict__ recv_buf, size_t count, int self, int world_size) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  constexpr size_t kMaxChunk = kStageSlotBytes / sizeof(uint16_t);

  for (size_t off = 0; off < count; off += kMaxChunk) {
    const size_t chunk = (count - off > kMaxChunk) ? kMaxChunk : (count - off);
    const uint32_t slot = cur_gen & 1u;
    const uint16_t* src_c = send_buf + off;
    uint16_t* dst_c = recv_buf + off;
    uint16_t* self_in = static_cast<uint16_t*>(tbl->stage_in[slot][self]);
    for (size_t i = tid; i < chunk; i += stride) self_in[i] = src_c[i];

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, W, cur_gen);

    const size_t slice = (chunk + static_cast<size_t>(W) - 1u) /
                         static_cast<size_t>(W);
    const size_t my_start =
        min(static_cast<size_t>(self) * slice, chunk);
    const size_t my_end = min(my_start + slice, chunk);
    uint16_t* self_out = static_cast<uint16_t*>(tbl->stage_out[slot][self]);
    for (size_t i = my_start + tid; i < my_end; i += stride) {
      float acc = 0.0f;
      for (int p = 0; p < W; ++p) {
        const uint16_t* ptr =
            static_cast<const uint16_t*>(tbl->stage_in[slot][p]);
        const uint16_t raw = (p == self) ? src_c[i] : ld_global_cv_u16(ptr + i);
        acc += bf16_u16_to_f32(raw);
      }
      const uint16_t out_b = f32_to_bf16_u16_rn(acc);
      self_out[i - my_start] = out_b;
      dst_c[i] = out_b;
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->gather_flags[slot], self, W, cur_gen);

    for (int p = 0; p < W; ++p) {
      if (p == self) continue;
      const size_t p_start = min(static_cast<size_t>(p) * slice, chunk);
      const size_t p_end = min(p_start + slice, chunk);
      const uint16_t* peer_out =
          static_cast<const uint16_t*>(tbl->stage_out[slot][p]);
      for (size_t i = p_start + tid; i < p_end; i += stride) {
        dst_c[i] = ld_global_cv_u16(peer_out + (i - p_start));
      }
    }
    ++cur_gen;
  }
  p2p_commit_generation(tbl, cur_gen - 1u);
}

__global__ __launch_bounds__(256, 4) void local_reduce_sum_bf16_kernel(
    const uint16_t* __restrict__ stacked, uint16_t* __restrict__ out,
    size_t count, int world_size) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < count; i += stride) {
    float acc = 0.0f;
    for (int r = 0; r < world_size; ++r) {
      acc += bf16_u16_to_f32(stacked[static_cast<size_t>(r) * count + i]);
    }
    out[i] = f32_to_bf16_u16_rn(acc);
  }
}

template <int Mode>
OnecatStatus launch_host_shm_typed(P2PGroup& g, const P2PDevTable* tbl,
                                   const uint4* in_v, uint4* out_v,
                                   size_t total_bytes, int npack, int self,
                                   cudaStream_t cu_stream) {
  const int W = g.world_size;
  auto run = [&]<int kW>() -> OnecatStatus {
    if (total_bytes < kHostShmOneShotBytes) {
      host_shm_oneshot_kernel<kW, Mode>
          <<<1, kHostShmThreads, 0, cu_stream>>>(tbl, in_v, out_v, npack, self,
                                                 W);
    } else if (total_bytes < kHostShmTwoShotBytes) {
      host_shm_twoshot_kernel<kW, Mode, false>
          <<<1, kHostShmThreads, 0, cu_stream>>>(tbl, in_v, out_v, npack, self,
                                                 W);
    } else {
      // Single-buffered DMA destination (see kHostShmDmaOffset proof above).
      // Copy only peers' slices ([0, my_start) and [my_end, npack)), skipping
      // own slice which Phase 2 reads directly from device `in_v`.
      uint8_t* dma_dst =
          static_cast<uint8_t*>(g.stage_in[0][self]) + kHostShmDmaOffset;
      const auto* src_bytes = reinterpret_cast<const uint8_t*>(in_v);
      const size_t chunk = static_cast<size_t>((npack + W - 1) / W);
      const size_t my_start_b =
          std::min<size_t>(static_cast<size_t>(self) * chunk,
                           static_cast<size_t>(npack)) << 4;
      const size_t my_end_b =
          std::min<size_t>(my_start_b + (chunk << 4), total_bytes);
      if (my_start_b > 0) {
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(dma_dst, src_bytes, my_start_b,
                                          cudaMemcpyDeviceToHost, cu_stream));
      }
      if (my_end_b < total_bytes) {
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(dma_dst + my_end_b,
                                          src_bytes + my_end_b,
                                          total_bytes - my_end_b,
                                          cudaMemcpyDeviceToHost, cu_stream));
      }
      host_shm_twoshot_kernel<kW, Mode, true>
          <<<1, kHostShmThreads, 0, cu_stream>>>(tbl, in_v, out_v, npack, self,
                                                 W);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  };
  if (W == 2) return run.template operator()<2>();
  if (W == 3) return run.template operator()<3>();
  if (W == 4) return run.template operator()<4>();
  if (W == 8) return run.template operator()<8>();
  return run.template operator()<0>();
}

}  // namespace

// Entry point called from p2p_all_reduce for Chip One P2P=0 HostShmAllreduce.
// Sets *handled = true when dispatched.
OnecatStatus try_sm80_host_shm_allreduce(OnecatComm comm, const void* send_buf,
                                         void* recv_buf, size_t count,
                                         OnecatDtype dtype,
                                         cudaStream_t cu_stream,
                                         bool* handled) {
  *handled = false;
  auto& g = *comm->p2p_group;
  if (!g.host_mapped || g.all_p2p) return ONECAT_OK;
  const size_t elem_bytes = dtype_element_bytes(dtype);
  const size_t total_bytes = count * elem_bytes;
  const bool a16 = (((reinterpret_cast<uintptr_t>(send_buf) |
                      reinterpret_cast<uintptr_t>(recv_buf)) &
                     15u) == 0u) &&
                   ((total_bytes & 15u) == 0u);
  if (!a16 || total_bytes == 0 || total_bytes > kHostShmMaxBytes) {
    return ONECAT_OK;
  }
  const int npack = static_cast<int>(total_bytes >> 4);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const auto* in_v = static_cast<const uint4*>(send_buf);
  auto* out_v = static_cast<uint4*>(recv_buf);
  *handled = true;
  if (dtype == ONECAT_DTYPE_BF16) {
    return launch_host_shm_typed<2>(g, tbl, in_v, out_v, total_bytes, npack,
                                    comm->rank, cu_stream);
  }
  if (dtype == ONECAT_DTYPE_FP16) {
    return launch_host_shm_typed<1>(g, tbl, in_v, out_v, total_bytes, npack,
                                    comm->rank, cu_stream);
  }
  return launch_host_shm_typed<0>(g, tbl, in_v, out_v, total_bytes, npack,
                                  comm->rank, cu_stream);
}

// Entry point called from p2p_all_reduce_ex for TP=3 Ring3 (arbitrary size via
// cut-through chunking) & native BF16 P2P AR.
OnecatStatus sm80_p2p_all_reduce_ext(OnecatComm comm, const void* send_buf,
                                     void* recv_buf, size_t count,
                                     OnecatDtype dtype, uint32_t flags,
                                     cudaStream_t cu_stream) {
  auto& g = *comm->p2p_group;
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;
  const int W = g.world_size;
  const bool ptrs_vec16 = (((reinterpret_cast<uintptr_t>(send_buf) |
                             reinterpret_cast<uintptr_t>(recv_buf)) &
                            15u) == 0u);
  const size_t elem_bytes = dtype_element_bytes(dtype);
  const size_t total_bytes = count * elem_bytes;
  const bool fast4 = (dtype == ONECAT_DTYPE_FP32) ||
                     ((flags & ONECAT_COMM_AR_FLAG_FAST_RING) != 0u);
  const bool in_fp32 = (dtype == ONECAT_DTYPE_FP16) &&
                       ((flags & ONECAT_COMM_AR_FLAG_FP32_TO_FP16) != 0u);

  if (g.all_p2p && W == 3 && ptrs_vec16 && (total_bytes & 15u) == 0u) {
    if (total_bytes > kCeRingMinBytes && g.ce_flags[self] != nullptr) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      const bool capturing =
          (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
           cap_st != cudaStreamCaptureStatusNone);
      if (!capturing) {
        const void* ce_in = send_buf;
        if (in_fp32) {
          const int c_blocks = static_cast<int>(std::min<size_t>(
              std::max<size_t>(1u, (count + 2047u) / 2048u), 512u));
          cast_fp32_to_fp16_kernel<<<c_blocks, 256, 0, cu_stream>>>(
              static_cast<const float*>(send_buf),
              static_cast<__half*>(recv_buf), count);
          ONECAT_CUDA_CHECK(cudaGetLastError());
          ce_in = recv_buf;
        }
        return launch_sm80_ce_ring_allreduce(g, self, ce_in, recv_buf,
                                             total_bytes, dtype, cu_stream);
      }
    }
    const size_t total_packs = total_bytes >> 4;
    const size_t max_chunk_packs =
        (fast4 ? kRing3Max4Bytes : kRing3MaxBytes) >> 4;
    const auto* in_v = static_cast<const uint4*>(send_buf);
    auto* out_v = static_cast<uint4*>(recv_buf);
    for (size_t off = 0; off < total_packs; off += max_chunk_packs) {
      const int npack = static_cast<int>(
          std::min<size_t>(total_packs - off, max_chunk_packs));
      const size_t chunk_bytes = static_cast<size_t>(npack) << 4;
      const int blocks = (chunk_bytes <= 65536u) ? 1 : 2;
      const uint4* c_in = in_v + (in_fp32 ? (off * 2u) : off);
      uint4* c_out = out_v + off;
      if (dtype == ONECAT_DTYPE_BF16) {
        if (fast4) {
          ring3_allreduce_sm80_kernel<2, true, false>
              <<<blocks, kRing3Threads, 0, cu_stream>>>(tbl, c_in, c_out, npack,
                                                        self);
        } else {
          ring3_allreduce_sm80_kernel<2, false, false>
              <<<blocks, kRing3Threads, 0, cu_stream>>>(tbl, c_in, c_out, npack,
                                                        self);
        }
      } else if (dtype == ONECAT_DTYPE_FP16) {
        if (in_fp32 && fast4) {
          ring3_allreduce_sm80_kernel<1, true, true>
              <<<blocks, kRing3Threads, 0, cu_stream>>>(tbl, c_in, c_out, npack,
                                                        self);
        } else if (in_fp32) {
          ring3_allreduce_sm80_kernel<1, false, true>
              <<<blocks, kRing3Threads, 0, cu_stream>>>(tbl, c_in, c_out, npack,
                                                        self);
        } else if (fast4) {
          ring3_allreduce_sm80_kernel<1, true, false>
              <<<blocks, kRing3Threads, 0, cu_stream>>>(tbl, c_in, c_out, npack,
                                                        self);
        } else {
          ring3_allreduce_sm80_kernel<1, false, false>
              <<<blocks, kRing3Threads, 0, cu_stream>>>(tbl, c_in, c_out, npack,
                                                        self);
        }
      } else {
        ring3_allreduce_sm80_kernel<0, true, false>
            <<<blocks, kRing3Threads, 0, cu_stream>>>(tbl, c_in, c_out, npack,
                                                      self);
      }
      ONECAT_CUDA_CHECK(cudaGetLastError());
    }
    return ONECAT_OK;
  }

  if (g.all_p2p && (W == 2 || W == 4) && ptrs_vec16 &&
      (total_bytes & 15u) == 0u && (total_bytes >> 4) <= kLlArMaxPayloadU4) {
    const int npack = static_cast<int>(total_bytes >> 4);
    const auto* in_v = static_cast<const uint4*>(send_buf);
    auto* out_v = static_cast<uint4*>(recv_buf);
    auto run_ll = [&]<int kW>() {
      if (dtype == ONECAT_DTYPE_BF16) {
        p2p_ll_allreduce_sm80_kernel<kW, 2>
            <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v,
                                                          npack, self);
      } else if (dtype == ONECAT_DTYPE_FP16) {
        p2p_ll_allreduce_sm80_kernel<kW, 1>
            <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v,
                                                          npack, self);
      } else {
        p2p_ll_allreduce_sm80_kernel<kW, 0>
            <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v,
                                                          npack, self);
      }
    };
    if (W == 2) run_ll.template operator()<2>();
    else run_ll.template operator()<4>();
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  if (dtype != ONECAT_DTYPE_BF16) {
    detail::set_last_error(
        "sm80_p2p_all_reduce_ext: non-BF16 fallback unexpectedly reached");
    return ONECAT_ERR_UNSUPPORTED;
  }

  // Native BF16 oneshot / RS+AG fallback (works for both P2P=1 and host_mapped > 512 KiB).
  const auto* src_u16 = static_cast<const uint16_t*>(send_buf);
  auto* dst_u16 = static_cast<uint16_t*>(recv_buf);
  if (count <= kOneShotMaxElems) {
    const int blocks =
        static_cast<int>(std::min<size_t>(
            std::max<size_t>(1u, (count + 2047u) / 2048u),
            static_cast<size_t>(kMaxBarrierBlocks)));
    auto run_os = [&]<int kW>() {
      if (ptrs_vec16) {
        p2p_allreduce_oneshot_bf16_kernel<kW, true>
            <<<blocks, 256, 0, cu_stream>>>(tbl, src_u16, dst_u16, count, self,
                                            W);
      } else {
        p2p_allreduce_oneshot_bf16_kernel<kW, false>
            <<<blocks, 256, 0, cu_stream>>>(tbl, src_u16, dst_u16, count, self,
                                            W);
      }
    };
    if (W == 2) run_os.template operator()<2>();
    else if (W == 3) run_os.template operator()<3>();
    else if (W == 4) run_os.template operator()<4>();
    else run_os.template operator()<0>();
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  const size_t max_chunk = kStageSlotBytes / sizeof(uint16_t);
  const size_t slice_elems =
      std::min<size_t>(count, max_chunk) / static_cast<size_t>(W);
  const int blocks = static_cast<int>(std::min<size_t>(
      std::max<size_t>(1u, (slice_elems + 255u) / 256u),
      static_cast<size_t>(kMaxBarrierBlocks)));
  if (W == 2) {
    p2p_allreduce_rs_ag_bf16_kernel<2>
        <<<blocks, 256, 0, cu_stream>>>(tbl, src_u16, dst_u16, count, self, W);
  } else if (W == 3) {
    p2p_allreduce_rs_ag_bf16_kernel<3>
        <<<blocks, 256, 0, cu_stream>>>(tbl, src_u16, dst_u16, count, self, W);
  } else if (W == 4) {
    p2p_allreduce_rs_ag_bf16_kernel<4>
        <<<blocks, 256, 0, cu_stream>>>(tbl, src_u16, dst_u16, count, self, W);
  } else {
    p2p_allreduce_rs_ag_bf16_kernel<0>
        <<<blocks, 256, 0, cu_stream>>>(tbl, src_u16, dst_u16, count, self, W);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus sm80_launch_local_reduce_sum_bf16(const void* stacked_in,
                                               void* out, size_t count,
                                               int world_size, int blocks,
                                               cudaStream_t cu_stream) {
  local_reduce_sum_bf16_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
      static_cast<const uint16_t*>(stacked_in), static_cast<uint16_t*>(out),
      count, world_size);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus sm80_launch_cast_fp32_to_fp16(const void* src_fp32, void* dst_fp16,
                                           size_t count, OnecatStream stream) {
  if (count == 0) return ONECAT_OK;
  const int dev = detail::unwrap_stream_device(stream);
  detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);
  const int blocks = static_cast<int>(std::min<size_t>(
      std::max<size_t>(1u, (count + 2047u) / 2048u), 512u));
  cast_fp32_to_fp16_kernel<<<blocks, 256, 0, detail::unwrap_stream(stream)>>>(
      static_cast<const float*>(src_fp32), static_cast<__half*>(dst_fp16),
      count);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

void preload_comm_sm80_allreduce_module(int world_size) {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, cast_fp32_to_fp16_kernel);
  (void)cudaFuncGetAttributes(&attr, ce_ring_set_flag_kernel);
  (void)cudaFuncGetAttributes(&attr, ce_ring_wait_flag_kernel);
  (void)cudaFuncGetAttributes(&attr, ce_ring_wait2_flag_kernel);
  (void)cudaFuncGetAttributes(&attr, ce_ring_add_vec16_kernel<0>);
  (void)cudaFuncGetAttributes(&attr, ce_ring_add_vec16_kernel<1>);
  (void)cudaFuncGetAttributes(&attr, ce_ring_add_vec16_kernel<2>);
  (void)cudaFuncGetAttributes(&attr, ce_ring_sum3_vec16_kernel<0>);
  (void)cudaFuncGetAttributes(&attr, ce_ring_sum3_vec16_kernel<1>);
  (void)cudaFuncGetAttributes(&attr, ce_ring_sum3_vec16_kernel<2>);
  auto touch = [&]<int kW>() {
    (void)cudaFuncGetAttributes(&attr, host_shm_oneshot_kernel<kW, 2>);
    (void)cudaFuncGetAttributes(&attr, host_shm_twoshot_kernel<kW, 2, false>);
    (void)cudaFuncGetAttributes(&attr, host_shm_twoshot_kernel<kW, 2, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_oneshot_bf16_kernel<kW, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_bf16_kernel<kW>);
  };
  if (world_size == 2) {
    touch.template operator()<2>();
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_sm80_kernel<2, 2>);
  } else if (world_size == 3) {
    touch.template operator()<3>();
    (void)cudaFuncGetAttributes(&attr, ring3_allreduce_sm80_kernel<1, false, false>);
    (void)cudaFuncGetAttributes(&attr, ring3_allreduce_sm80_kernel<1, true, false>);
    (void)cudaFuncGetAttributes(&attr, ring3_allreduce_sm80_kernel<1, true, true>);
    (void)cudaFuncGetAttributes(&attr, ring3_allreduce_sm80_kernel<1, false, true>);
    (void)cudaFuncGetAttributes(&attr, ring3_allreduce_sm80_kernel<2, false, false>);
    (void)cudaFuncGetAttributes(&attr, ring3_allreduce_sm80_kernel<2, true, false>);
    (void)cudaFuncGetAttributes(&attr, ring3_allreduce_sm80_kernel<0, true, false>);
  } else if (world_size == 4) {
    touch.template operator()<4>();
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_sm80_kernel<4, 2>);
  } else {
    touch.template operator()<0>();
  }
}

}  // namespace onecat::comm
