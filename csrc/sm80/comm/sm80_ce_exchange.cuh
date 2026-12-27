// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Large exchanges between two or three cards on the copy engines.
//
// Over PCIe Gen4 x16 a kernel that stores into the other card moves 8 to 17 GB/s. A copy engine moves
// 25 GB/s each way with both directions busy, and leaves the SMs to other streams. Data lands in the
// peer's stage slots, flags in `P2PGroup::ce_flags` tell when. Both ranks make the same calls in the
// same order, on the stream that owns this group's stage slots.
#pragma once

#include "comm/nvlink_comm_common.cuh"

#include <array>

namespace onecat::comm {

/// Smallest message per direction that goes to the copy engines.
inline constexpr size_t kCeExchangeMinBytes = size_t{256} << 10;

/// True when the copy engines should carry `bytes` per direction: two ranks with peer access, 16-byte
/// alignment, and a stream that is not recording a graph (the epoch is counted on the host).
bool ce_exchange_fits(const P2PGroup& g, int self, size_t bytes, uintptr_t address_bits,
                      cudaStream_t stream);

/// Stage slots of a round, `kStageSlotBytes` each. Push kernels write into the peer's `stage_in` without
/// asking, so what lands in `kPartial` has to be read before the last `meet` of the round. They write into
/// `stage_out` only after a barrier, so the two result slots may be read after it.
enum class CeSlot { kPartial, kResult0, kResult1 };

/// One round trip through the stage slots.
class CeRound {
 public:
  CeRound(P2PGroup& g, int self, cudaStream_t stream);

  /// Both streams have come this far. The first call of a round frees the peer's slots for `push`; a later
  /// one also means that everything pushed before it has landed. At most three per round.
  OnecatStatus meet();
  /// Copies `bytes` at `src` into `slot` of the peer.
  OnecatStatus push(CeSlot slot, const void* src, size_t bytes);
  /// Copies what the peer pushed into `slot` to `dst`.
  OnecatStatus take(CeSlot slot, void* dst, size_t bytes);

 private:
  P2PGroup& g_;
  int self_;
  int peer_;
  int meets_ = 0;
  uint32_t epoch_;
  cudaStream_t stream_;
};

/// `recv[r] = send of rank r`, slices of `slice_bytes`. In place when `send` is this rank's slice of `recv`.
OnecatStatus ce_all_gather(P2PGroup& g, int self, const uint8_t* send, uint8_t* recv, size_t slice_bytes,
                           cudaStream_t stream);

/// `recv[r] = slice `self` of the send buffer of rank r`.
OnecatStatus ce_all_to_all(P2PGroup& g, int self, const uint8_t* send, uint8_t* recv, size_t slice_bytes,
                           cudaStream_t stream);

/// Whether the data of one of three cards goes to the others in a chain: a card that stores into both at once is slow over PCIe.
bool chain_broadcast_fits(const P2PGroup& g, const void* data, size_t bytes);

/// `data` of rank `root` for all ranks, each with the same address range of its own. May be recorded in a graph.
OnecatStatus chain_broadcast(P2PGroup& g, int self, void* data, size_t bytes, int root, cudaStream_t stream);

/// One round between three ranks: each sends to both others and waits for both. It uses the flags of the ring in sm80_allreduce.cu
/// and counts the same epochs. A peer that stays away for a minute ends the program.
class CeTriple {
 public:
  /// Two flags each: the first is written by the next rank, the second by the one before. `kMore` is for a third message from the
  /// same rank; two-rank rounds, which use its flags as well, do not happen among three ranks.
  enum class Flag { kPart = 0, kSum = 2, kReady = 6, kMore = 8 };

  /// Three ranks with peer access, on a stream that is not recording a graph.
  static bool fits(const P2PGroup& g, int self, cudaStream_t stream);
  CeTriple(P2PGroup& g, int self, cudaStream_t stream);

  int next() const { return self_ == 2 ? 0 : self_ + 1; }
  int prev() const { return self_ == 0 ? 2 : self_ - 1; }
  /// The peers in the order of their copies. If one card has a narrower link, copies into it are on their way all the time.
  std::array<int, 2> peers() const;
  /// All streams have come this far: the slots of the round before are free again.
  OnecatStatus meet() const;
  OnecatStatus send(int peer, void* to, const void* from, size_t bytes, Flag flag) const;
  /// What both peers have sent with `flag` is there.
  OnecatStatus wait(Flag flag) const;
  /// What this one has sent is there.
  OnecatStatus wait(int peer, Flag flag) const;

 private:
  uint32_t* flag(int rank, Flag kind, int from) const;

  P2PGroup& g_;
  int self_;
  uint32_t epoch_;
  cudaStream_t stream_;
};

}  // namespace onecat::comm
