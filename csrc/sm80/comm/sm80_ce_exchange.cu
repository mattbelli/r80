// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Large exchanges between two or three cards on the copy engines, see sm80_ce_exchange.cuh.
#include "comm/sm80_ce_exchange.cuh"

#include <algorithm>

namespace onecat::comm {

namespace {

constexpr int kFirstFlag = 8;  // flags 0 to 7 belong to the three-card ring in sm80_allreduce.cu
constexpr int kMaxMeets = 3;
static_assert(kFirstFlag + kMaxMeets <= static_cast<int>(kCeRingFlagSlots));
static_assert(static_cast<int>(CeTriple::Flag::kMore) + 2 <= static_cast<int>(kCeRingFlagSlots));

// Tells the peer that this stream has come here, then waits for the peer's stream to do the same.
__global__ __launch_bounds__(32, 1) void ce_meet_kernel(uint32_t* peer_flag, const uint32_t* my_flag,
                                                        uint32_t epoch) {
  if (threadIdx.x == 0) {
    st_release_sys_u32(peer_flag, epoch);
    for (PeerWait wait; static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - epoch) < 0;) wait.turn();
  }
}

// Sets one flag of each peer, or waits for both of this rank's own.
__global__ __launch_bounds__(32, 1) void ce_flags_kernel(uint32_t* __restrict__ a, uint32_t* __restrict__ b, uint32_t epoch, bool wait) {
  if (threadIdx.x != 0) return;
  if (!wait) {
    st_release_sys_u32(a, epoch);
    if (b != nullptr) st_release_sys_u32(b, epoch);
    return;
  }
  uint64_t start, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  for (uint32_t turn = 1u; static_cast<int32_t>(ld_acquire_sys_u32(a) - epoch) < 0 || static_cast<int32_t>(ld_acquire_sys_u32(b) - epoch) < 0;
       ++turn) {
    if ((turn & 0xFFFFu) != 0u) continue;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (now - start > 60000000000ull) __trap();
  }
}

__global__ __launch_bounds__(256, 4) void ce_local_copy_kernel(uint4* __restrict__ dst,
                                                               const uint4* __restrict__ src, size_t n) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = src[i];
  }
}

OnecatStatus local_copy(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
  const size_t n = bytes >> 4;
  const int blocks = static_cast<int>(std::clamp<size_t>((n + 255u) / 256u, 1u, 504u));
  ce_local_copy_kernel<<<blocks, 256, 0, stream>>>(static_cast<uint4*>(dst), static_cast<const uint4*>(src), n);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

void* stage_slot(const P2PGroup& g, int rank, CeSlot slot) {
  if (slot == CeSlot::kPartial) return g.stage_in[0][rank];
  return g.stage_out[slot == CeSlot::kResult0 ? 0 : 1][rank];
}

// Sends `bytes` at `src` to the peer and receives as many at `dst`, which may be the same memory.
OnecatStatus ce_swap(P2PGroup& g, int self, const uint8_t* src, uint8_t* dst, size_t bytes,
                     cudaStream_t stream) {
  for (size_t off = 0; off < bytes; off += 2u * kStageSlotBytes) {
    const size_t n0 = std::min(bytes - off, kStageSlotBytes);
    const size_t n1 = std::min(bytes - off - n0, kStageSlotBytes);
    CeRound ce(g, self, stream);
    OnecatStatus st = ce.meet();
    if (st == ONECAT_OK) st = ce.push(CeSlot::kResult0, src + off, n0);
    if (n1 > 0 && st == ONECAT_OK) st = ce.push(CeSlot::kResult1, src + off + n0, n1);
    if (st == ONECAT_OK) st = ce.meet();
    if (st == ONECAT_OK) st = ce.take(CeSlot::kResult0, dst + off, n0);
    if (n1 > 0 && st == ONECAT_OK) st = ce.take(CeSlot::kResult1, dst + off + n0, n1);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace

bool ce_exchange_fits(const P2PGroup& g, int self, size_t bytes, uintptr_t address_bits, cudaStream_t stream) {
  if (g.world_size != 2 || !g.all_p2p || g.ce_flags[self] == nullptr || bytes < kCeExchangeMinBytes ||
      ((address_bits | bytes) & 15u) != 0u) {
    return false;
  }
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(stream, &capture) == cudaSuccess && capture == cudaStreamCaptureStatusNone;
}

CeRound::CeRound(P2PGroup& g, int self, cudaStream_t stream)
    : g_(g), self_(self), peer_(self ^ 1), epoch_(++g.ce_epoch[self]), stream_(stream) {}

OnecatStatus CeRound::meet() {
  if (meets_ >= kMaxMeets) {
    detail::set_last_error("copy-engine exchange: more than %d meets in a round", kMaxMeets);
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t flag = static_cast<size_t>(kFirstFlag + meets_++) * kCeRingFlagStrideU32;
  ce_meet_kernel<<<1, 32, 0, stream_>>>(g_.ce_flags[peer_] + flag, g_.ce_flags[self_] + flag, epoch_);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus CeRound::push(CeSlot slot, const void* src, size_t bytes) {
  ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(stage_slot(g_, peer_, slot), g_.device_ids[peer_], src,
                                        g_.device_ids[self_], bytes, stream_));
  return ONECAT_OK;
}

OnecatStatus CeRound::take(CeSlot slot, void* dst, size_t bytes) {
  return local_copy(dst, stage_slot(g_, self_, slot), bytes, stream_);
}

OnecatStatus ce_all_gather(P2PGroup& g, int self, const uint8_t* send, uint8_t* recv, size_t slice_bytes,
                           cudaStream_t stream) {
  uint8_t* own = recv + static_cast<size_t>(self) * slice_bytes;
  uint8_t* other = recv + static_cast<size_t>(self ^ 1) * slice_bytes;
  const OnecatStatus st = ce_swap(g, self, send, other, slice_bytes, stream);
  return (st != ONECAT_OK || own == send) ? st : local_copy(own, send, slice_bytes, stream);
}

OnecatStatus ce_all_to_all(P2PGroup& g, int self, const uint8_t* send, uint8_t* recv, size_t slice_bytes,
                           cudaStream_t stream) {
  const size_t own = static_cast<size_t>(self) * slice_bytes, other = static_cast<size_t>(self ^ 1) * slice_bytes;
  const OnecatStatus st = ce_swap(g, self, send + other, recv + other, slice_bytes, stream);
  return (st != ONECAT_OK || recv == send) ? st : local_copy(recv + own, send + own, slice_bytes, stream);
}

bool CeTriple::fits(const P2PGroup& g, int self, cudaStream_t stream) {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  return g.world_size == 3 && g.all_p2p && g.ce_flags[self] != nullptr && cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
         capture == cudaStreamCaptureStatusNone;
}

CeTriple::CeTriple(P2PGroup& g, int self, cudaStream_t stream) : g_(g), self_(self), stream_(stream) {
  if (++g.ce_epoch[self] == 0u) ++g.ce_epoch[self];
  epoch_ = g.ce_epoch[self];
}

uint32_t* CeTriple::flag(int rank, Flag kind, int from) const {
  const int after = rank == 2 ? 0 : rank + 1;
  return g_.ce_flags[rank] + static_cast<size_t>(static_cast<int>(kind) + (from == after ? 0 : 1)) * kCeRingFlagStrideU32;
}

// The narrow link carries the most, so it must never wait: of the two cards beside it one sends there first, the other one last.
std::array<int, 2> CeTriple::peers() const {
  const int light = g_.light_rank;
  return next() == light || prev() == light ? std::array<int, 2>{prev(), next()} : std::array<int, 2>{next(), prev()};
}

OnecatStatus CeTriple::meet() const {
  ce_flags_kernel<<<1, 32, 0, stream_>>>(flag(next(), Flag::kReady, self_), flag(prev(), Flag::kReady, self_), epoch_, false);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return wait(Flag::kReady);
}

OnecatStatus CeTriple::send(int peer, void* to, const void* from, size_t bytes, Flag kind) const {
  ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(to, g_.device_ids[peer], from, g_.device_ids[self_], bytes, stream_));
  ce_flags_kernel<<<1, 32, 0, stream_>>>(flag(peer, kind, self_), nullptr, epoch_, false);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus CeTriple::wait(Flag kind) const {
  ce_flags_kernel<<<1, 32, 0, stream_>>>(flag(self_, kind, next()), flag(self_, kind, prev()), epoch_, true);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus CeTriple::wait(int peer, Flag kind) const {
  uint32_t* const only = flag(self_, kind, peer);
  ce_flags_kernel<<<1, 32, 0, stream_>>>(only, only, epoch_, true);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

void preload_comm_ce_module() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, ce_flags_kernel);
}

}  // namespace onecat::comm
