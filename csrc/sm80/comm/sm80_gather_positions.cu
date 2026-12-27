// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Rows of positions that three cards have found for each other, with 20 bits per position on the wire.
//
// Every rank packs its rows and copies them into the other two cards, where they are unpacked behind each other. One of the cards may
// have a link of a quarter of the width, so 37 % fewer bytes are 37 % less time.
#include "comm/sm80_ce_exchange.cuh"

#include <algorithm>

namespace onecat::comm {

namespace {

constexpr int kLanePositions = 8, kLaneWords = 5;  // 8 x 20 bits
constexpr uint32_t kNone = 0xFFFFFu;               // -1 in 20 bits
constexpr int kMostLanes = 512;

// Rows of `4 * lanes * 2` positions, one block each. A message holds the first words of all lanes, then the second ones, and so on.
__global__ __launch_bounds__(kMostLanes, 2) void pack_positions_kernel(const uint4* __restrict__ rows, uint32_t* __restrict__ message) {
  const size_t lanes = blockDim.x, t = threadIdx.x, row = blockIdx.x;
  const uint4 a = rows[row * lanes * 2u + t * 2u], b = rows[row * lanes * 2u + t * 2u + 1u];
  const uint32_t p[kLanePositions] = {a.x & kNone, a.y & kNone, a.z & kNone, a.w & kNone, b.x & kNone, b.y & kNone, b.z & kNone, b.w & kNone};
  uint32_t* const out = message + row * lanes * kLaneWords + t;
  out[0] = p[0] | (p[1] << 20);
  out[lanes] = (p[1] >> 12) | (p[2] << 8) | (p[3] << 28);
  out[2u * lanes] = (p[3] >> 4) | (p[4] << 16);
  out[3u * lanes] = (p[4] >> 16) | (p[5] << 4) | (p[6] << 24);
  out[4u * lanes] = (p[6] >> 8) | (p[7] << 12);
}

__device__ __forceinline__ uint32_t position(uint32_t bits) {
  const uint32_t v = bits & kNone;
  return v == kNone ? 0xFFFFFFFFu : v;
}

// Two messages, `first_blocks` rows of the first one and the rest of the second one.
__global__ __launch_bounds__(kMostLanes, 2) void unpack_positions_kernel(const uint32_t* __restrict__ first, const uint32_t* __restrict__ second,
                                                                         uint4* __restrict__ first_rows, uint4* __restrict__ second_rows,
                                                                         int first_blocks) {
  const size_t lanes = blockDim.x, t = threadIdx.x;
  const bool is_first = static_cast<int>(blockIdx.x) < first_blocks;
  const size_t row = is_first ? blockIdx.x : blockIdx.x - static_cast<size_t>(first_blocks);
  const uint32_t* const in = (is_first ? first : second) + row * lanes * kLaneWords + t;
  const uint32_t w0 = in[0], w1 = in[lanes], w2 = in[2u * lanes], w3 = in[3u * lanes], w4 = in[4u * lanes];
  uint4* const out = (is_first ? first_rows : second_rows) + row * lanes * 2u + t * 2u;
  out[0] = make_uint4(position(w0), position((w0 >> 20) | (w1 << 12)), position(w1 >> 8), position((w1 >> 28) | (w2 << 4)));
  out[1] = make_uint4(position((w2 >> 16) | (w3 << 16)), position(w3 >> 4), position((w3 >> 24) | (w4 << 8)), position(w4 >> 12));
}

size_t message_bytes(int per_row) { return static_cast<size_t>(per_row / kLanePositions) * kLaneWords * sizeof(uint32_t); }

int rows_per_rank(int num_rows) { return (num_rows + 2) / 3; }

}  // namespace

bool gather_positions_fits(const P2PGroup& g, int self, const int32_t* rows, int32_t num_rows, int32_t per_row, cudaStream_t stream) {
  return CeTriple::fits(g, self, stream) && per_row % kLanePositions == 0 && per_row <= kMostLanes * kLanePositions &&
         (reinterpret_cast<uintptr_t>(rows) & 15u) == 0u && rows_per_rank(num_rows) * message_bytes(per_row) <= kStageSlotBytes;
}

OnecatStatus p2p_gather_positions(OnecatComm comm, int32_t* rows, int32_t num_rows, int32_t per_row, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const int self = comm->rank, slice = rows_per_rank(num_rows), lanes = per_row / kLanePositions;
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const auto rows_of = [&](int rank) { return std::clamp(num_rows - rank * slice, 0, slice); };
  const auto place_of = [&](int rank) { return reinterpret_cast<uint4*>(rows + static_cast<size_t>(rank) * slice * per_row); };

  // Slots as in the sum: `stage_in[0]` takes what the next rank sends and `stage_in[1]` what the one before does.
  const CeTriple ce(g, self, cu_stream);
  const int next = ce.next(), prev = ce.prev();
  auto* const message = static_cast<uint32_t*>(g.stage_out[0][self]);
  if (rows_of(self) > 0) {
    pack_positions_kernel<<<rows_of(self), lanes, 0, cu_stream>>>(place_of(self), message);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  OnecatStatus st = ce.meet();
  for (const int peer : ce.peers()) {
    // Without rows of its own a rank still sets its flag.
    const size_t bytes = std::max(rows_of(self), 1) * message_bytes(per_row);
    if (st == ONECAT_OK) st = ce.send(peer, g.stage_in[peer == next ? 1 : 0][peer], message, bytes, CeTriple::Flag::kPart);
  }
  if (st == ONECAT_OK) st = ce.wait(CeTriple::Flag::kPart);
  if (st != ONECAT_OK) return st;
  if (const int others = rows_of(next) + rows_of(prev); others > 0) {
    unpack_positions_kernel<<<others, lanes, 0, cu_stream>>>(static_cast<const uint32_t*>(g.stage_in[0][self]),
                                                             static_cast<const uint32_t*>(g.stage_in[1][self]), place_of(next), place_of(prev),
                                                             rows_of(next));
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

void preload_comm_gather_module() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, pack_positions_kernel);
  (void)cudaFuncGetAttributes(&attr, unpack_positions_kernel);
}

}  // namespace onecat::comm
