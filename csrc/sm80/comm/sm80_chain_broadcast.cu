// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The data of one of three cards for the other two, passed on from card to card.
//
// A card whose program stores into both others at the same time moves 0.5 to 0.8 GB/s into each of them over PCIe. Into one of them it
// moves 5.5 GB/s over four lanes and 15 to 19 GB/s over sixteen. So the root stores into one neighbour only, and that one into the last.
#include "comm/sm80_ce_exchange.cuh"

namespace onecat::comm {

namespace {

constexpr size_t kPiecePacks = (size_t{1} << 20) >> 4;  // uint4 of the pieces, which follow each other from card to card
constexpr size_t kLeastBytes = 4096;                    // what is shorter spends its time in barriers anyway

// Between two barriers every piece moves one card further. What is stored before one barrier is read before the next one, so the slots of
// calls that follow stay free. `place`: 0 for the root, 2 for the last card.
__global__ __launch_bounds__(256, 4) void chain_broadcast_kernel(const P2PDevTable* __restrict__ tbl, uint4* __restrict__ data, size_t packs,
                                                                 int self, int place, int next) {
  uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t pieces = (packs + kPiecePacks - 1) / kPiecePacks, behind = static_cast<size_t>(place);
  for (size_t phase = 0; phase < pieces + 2; ++phase) {
    const uint32_t slot = gen & 1u;
    if (phase >= behind && phase - behind < pieces) {
      uint4* const piece = data + (phase - behind) * kPiecePacks;
      const size_t left = packs - (phase - behind) * kPiecePacks, count = left < kPiecePacks ? left : kPiecePacks;
      const uint4* const from = place == 0 ? piece : static_cast<const uint4*>(tbl->stage_in[slot ^ 1u][self]);
      uint4* const to = place == 2 ? nullptr : static_cast<uint4*>(tbl->stage_in[slot][next]);
      for (size_t i = tid; i < count; i += stride) {
        const uint4 v = ld_global_cv_v4_u32(from + i);
        if (place > 0) piece[i] = v;
        if (place < 2) st_cg_v4_u32(to + i, v);
      }
    }
    if (phase <= pieces) {
      p2p_block_barrier<3>(tbl->ready_flags[slot], self, 3, gen);
      ++gen;
    }
  }
  p2p_commit_generation(tbl, gen - 1u);
}

}  // namespace

bool chain_broadcast_fits(const P2PGroup& g, const void* data, size_t bytes) {
  return g.world_size == 3 && g.all_p2p && bytes > kLeastBytes && ((bytes | reinterpret_cast<uintptr_t>(data)) & 15u) == 0u;
}

OnecatStatus chain_broadcast(P2PGroup& g, int self, void* data, size_t bytes, int root, cudaStream_t stream) {
  // A narrow link carries the data once: its card comes last if it is not the root.
  const int after = root == 2 ? 0 : root + 1, before = 3 - root - after;
  const int second = after == g.light_rank ? before : after, last = 3 - root - second;
  const int place = self == root ? 0 : (self == second ? 1 : 2);
  chain_broadcast_kernel<<<choose_ar_blocks(bytes, 16), kThreadsPerBlock, 0, stream>>>(g.dev_tables[self], static_cast<uint4*>(data), bytes >> 4,
                                                                                    self, place, place == 0 ? second : last);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

void preload_comm_chain_module() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, chain_broadcast_kernel);
}

}  // namespace onecat::comm
