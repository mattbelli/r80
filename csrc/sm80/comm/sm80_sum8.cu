// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Sum over three cards in 8 bits, alone or with residual add and RMS norm, for cards that only PCIe joins.
//
// Small steps go through one kernel that stores into the other cards. A card that stores into two others at the same time gets less than a
// GB/s to each (bench of 12-26 on three A100s: 5.5 GB/s over 4 lanes and 15 to 19 over 16 when it stores into one), so every rank sends to
// the rank before it and to nobody else: the numbers travel in a chain. Large steps go through the copy engines: every row has an owner that
// gets the parts of the others and sends the sum back. Beside a narrow link no row crosses it twice in the same direction. All ranks go on
// with the same bits. See sm80_sum8.cuh for the format.
#include "comm/sm80_ce_exchange.cuh"
#include "comm/sm80_sum8.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace onecat::comm {

namespace {

using namespace sum8;

__host__ __device__ constexpr int next_of(int rank) { return rank == 2 ? 0 : rank + 1; }
__host__ __device__ constexpr int prev_of(int rank) { return rank == 0 ? 2 : rank - 1; }

__device__ __forceinline__ uint32_t ld_volatile_u8(const uint8_t* ptr) {
  uint32_t v;
  asm volatile("ld.volatile.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

// ---- Small steps: one kernel that stores into the other cards and waits for what they store here ----

// Rows of one launch. All its blocks have to be on the card together, and a stage holds 160 rows of 6,144 numbers.
constexpr int kPushRows = 126;
constexpr int kPlaces = 2;  // of a tile in a stage: what the rank waits for first, and the sum if that comes later

struct PushParams {
  uint4* inbox[3];   // `ll_ar_buf[0]` of every rank: three stages of `kRing3StagePacks`
  uint32_t* state;   // stage of this call, blocks that have started, packs used in each stage
  int32_t self;
  int32_t light;     // the rank with the narrowest link, or -1
};

// An index into the array itself would put it on the stack.
__device__ __forceinline__ uint4* inbox_of(const PushParams& p, int rank) {
  return rank == 0 ? p.inbox[0] : (rank == 1 ? p.inbox[1] : p.inbox[2]);
}

// Every lane of a warp takes part. The scales leave as two stores of 16 bytes: single bytes would cross the link in 32 packets, which took
// longer than all the codes.
__device__ __forceinline__ void send(uint4* tile, int lane, const Packed& p) {
  st_volatile_v4_u32(tile + lane, p.codes);
  uint32_t four = p.scale << (8 * (lane & 3));
  four |= __shfl_xor_sync(0xFFFFFFFFu, four, 1);
  four |= __shfl_xor_sync(0xFFFFFFFFu, four, 2);
  const uint32_t second = __shfl_xor_sync(0xFFFFFFFFu, four, 4), third = __shfl_xor_sync(0xFFFFFFFFu, four, 8);
  const uint32_t fourth = __shfl_xor_sync(0xFFFFFFFFu, four, 12);
  if ((lane & 15) == 0) st_volatile_v4_u32(tile + 32 + (lane >> 4), make_uint4(four, second, third, fourth));
}

__device__ __forceinline__ Packed receive(const uint4* tile, int lane) {
  Packed p;
  p.codes = ll_ar_poll_peer<false>(tile + lane);
  const uint8_t* scale = reinterpret_cast<const uint8_t*>(tile + 32) + lane;
  p.scale = ld_volatile_u8(scale);
  for (PeerWait wait; p.scale == 0xFFu; wait.turn()) p.scale = ld_volatile_u8(scale);
  return p;
}

// One block per row, one warp per tile. The stages and their counters are those of `ring3_allreduce_sm80_kernel`, so calls of both may
// follow each other in any order.
template <class Step>
__global__ __launch_bounds__(1024, 1) void sum8_push_kernel(const Step step, const PushParams p) {
  const int lane = static_cast<int>(threadIdx.x) & 31, tile = static_cast<int>(threadIdx.x) >> 5;
  const int tiles = static_cast<int>(blockDim.x) >> 5, row = static_cast<int>(blockIdx.x);
  const uint32_t stage = ld_global_cv_u32(p.state);
  const uint32_t old = stage == 0u ? 2u : stage - 1u;
  const int old_packs = static_cast<int>(ld_global_cv_u32(p.state + 2u + old));
  float v[kLaneNumbers];
  step.load(static_cast<size_t>(row), v);
  const typename Step::Before before = step.before(static_cast<size_t>(row));
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(p.state + 1u, 1u);

  // The numbers of a tile start at one rank: it sends its part, the next one in the chain adds its own and sends on, the last one has the sum
  // and sends it to the first, which passes it on to the second. So one of the three links carries them twice: with a narrow link among them
  // all tiles start such that it is the link between the other two cards.
  const int start = p.light < 0 ? tile * 3 / tiles : prev_of(p.light);
  const int hop = (start - p.self + 3) % 3;
  const size_t at = static_cast<size_t>(stage) * kRing3StagePacks + static_cast<size_t>(row * tiles + tile) * (kPlaces * kTilePacks);
  uint4* const out = inbox_of(p, prev_of(p.self)) + at;
  if (hop == 0) send(out, lane, pack(v));
  // The stage of the last call becomes free again while the parts are on their way.
  const uint4 empty = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  uint4* const mine = inbox_of(p, p.self);
  uint4* const used = mine + static_cast<size_t>(old) * kRing3StagePacks;
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < old_packs; i += stride) st_cg_v4_u32(used + i, empty);

  Packed sum = receive(mine + at, lane);
  if (hop == 0) {
    send(out + kTilePacks, lane, sum);
  } else {
    unpack<true>(sum, v);
    sum = pack(v);
    send(out, lane, sum);
    if (hop == 1) sum = receive(mine + at + kTilePacks, lane);
  }
  unpack<false>(sum, v);
  step.close(static_cast<size_t>(row), before, v);

  if (blockIdx.x == 0 && threadIdx.x == 0) {
    // Blocks that start late still have to read the number of this stage.
    wait_for_all_blocks(p.state + 1u);
    p.state[2u + stage] = gridDim.x * static_cast<uint32_t>(tiles * kPlaces * kTilePacks);
    p.state[1u] = 0u;
    p.state[0u] = stage == 2u ? 0u : stage + 1u;
    __threadfence();
  }
}

// ---- Large steps: whole rows on the copy engines ----

// Row `r` of a message: its codes, then its scales.
__device__ __forceinline__ size_t row_packs(int width) { return static_cast<size_t>(width >> 4) + (width >> 8); }

__device__ __forceinline__ void store_row(uint4* rows, size_t r, int width, const Packed& p) {
  uint4* row = rows + r * row_packs(width);
  row[threadIdx.x] = p.codes;
  reinterpret_cast<uint8_t*>(row + (width >> 4))[threadIdx.x] = static_cast<uint8_t>(p.scale);
}

__device__ __forceinline__ Packed load_row(const uint4* rows, size_t r, int width) {
  const uint4* row = rows + r * row_packs(width);
  Packed p;
  p.codes = row[threadIdx.x];
  p.scale = reinterpret_cast<const uint8_t*>(row + (width >> 4))[threadIdx.x];
  return p;
}

// Rows of two ranks, `rows[0]` and then `rows[1]` blocks.
struct TwoShares {
  uint4* message[2];
  int32_t first[2];  // row of the step
  int32_t rows[2];
};

// What this block has of them.
struct ShareRow {
  uint4* message;
  size_t r;    // in the message
  size_t row;  // of the step
};

__device__ __forceinline__ ShareRow share_row(const TwoShares& s) {
  const int block = static_cast<int>(blockIdx.x), r = block - s.rows[0];
  if (r < 0) return {s.message[0], static_cast<size_t>(block), static_cast<size_t>(s.first[0] + block)};
  return {s.message[1], static_cast<size_t>(r), static_cast<size_t>(s.first[1] + r)};
}

// This rank's part of the rows that others own, packed.
template <class Step>
__global__ __launch_bounds__(1024, 1) void sum8_pack_rows_kernel(const Step step, const TwoShares s) {
  const ShareRow mine = share_row(s);
  float v[kLaneNumbers];
  step.load(mine.row, v);
  store_row(mine.message, mine.r, step.width, pack(v));
}

// This rank's part of rows that a second rank owns, with the part of a third one added.
template <class Step>
__global__ __launch_bounds__(1024, 1) void sum8_join_rows_kernel(const Step step, const uint4* __restrict__ part, uint4* __restrict__ out,
                                                                 int first) {
  const size_t r = blockIdx.x;
  float v[kLaneNumbers];
  step.load(static_cast<size_t>(first) + r, v);
  unpack<true>(load_row(part, r, step.width), v);
  store_row(out, r, step.width, pack(v));
}

// The rows that this rank owns: sums them, writes the sums to `out` and finishes the rows. The parts of the others come in two messages, or
// in one that has both.
template <class Step>
__global__ __launch_bounds__(1024, 1) void sum8_own_rows_kernel(const Step step, const uint4* __restrict__ part,
                                                                const uint4* __restrict__ second, uint4* __restrict__ out, int first) {
  const size_t r = blockIdx.x, row = static_cast<size_t>(first) + r;
  float v[kLaneNumbers];
  step.load(row, v);
  unpack<true>(load_row(part, r, step.width), v);
  if (second != nullptr) unpack<true>(load_row(second, r, step.width), v);
  const Packed sum = pack(v);
  store_row(out, r, step.width, sum);
  unpack<false>(sum, v);
  step.close(row, step.before(row), v);
}

// The rows of the other two ranks, from the sums that they sent.
template <class Step>
__global__ __launch_bounds__(1024, 1) void sum8_peer_rows_kernel(const Step step, const TwoShares s) {
  const ShareRow mine = share_row(s);
  float v[kLaneNumbers];
  unpack<false>(load_row(mine.message, mine.r, step.width), v);
  step.close(mine.row, step.before(mine.row), v);
}

#define SUM8_CHECK(expr)                       \
  do {                                         \
    const OnecatStatus st_ = (expr);           \
    if (st_ != ONECAT_OK) return st_;          \
  } while (0)

// The first `rows` rows of `step`, more than `kPushRows`: every rank owns a third.
template <class Step>
class LargeSum {
 public:
  LargeSum(P2PGroup& g, int self, const Step& step, int rows, cudaStream_t stream)
      : g_(g), self_(self), step_(step), stream_(stream), ce_(g, self, stream), threads_(step.width / kLaneNumbers) {
    for (int r = 0, at = 0; r < 3; ++r) {
      from_[r] = at;
      count_[r] = rows / 3 + (r < rows % 3 ? 1 : 0);
      at += count_[r];
    }
  }
  OnecatStatus run() const {
    SUM8_CHECK(ce_.meet());
    if (g_.light_rank < 0) return all_alike();
    const int narrow = g_.light_rank, helper = next_of(narrow), third = prev_of(narrow);
    if (self_ == narrow) return as_narrow(helper, third);
    return self_ == helper ? as_helper(narrow, third) : as_third(narrow, helper);
  }

 private:
  using Flag = CeTriple::Flag;

  OnecatStatus all_alike() const;
  // A narrow link carries every row once in each direction: the helper adds the part of the third rank to its own before it sends the
  // narrow card its rows, and passes on the sums that come back.
  OnecatStatus as_narrow(int helper, int third) const;
  OnecatStatus as_helper(int narrow, int third) const;
  OnecatStatus as_third(int narrow, int helper) const;

  // Four places for messages on every rank. A peer sends its sums when it has this rank's part, so that part may wait where they will land.
  uint4* slot(int rank, int i) const { return static_cast<uint4*>(i < 2 ? g_.stage_in[i][rank] : g_.stage_out[i - 2][rank]); }
  // Rows of the step that have been sent leave room there: a message takes half the space of as many rows.
  uint4* rows_of(int rank) const { return step_.room() + static_cast<size_t>(from_[rank]) * (step_.width >> 3); }
  TwoShares shares(int a, uint4* message_a, int b, uint4* message_b) const {
    return {{message_a, message_b}, {from_[a], from_[b]}, {count_[a], count_[b]}};
  }
  // `owner`'s rows.
  OnecatStatus send(int peer, int to, const uint4* message, int owner, Flag flag) const {
    const size_t row_bytes = static_cast<size_t>(step_.width) + step_.width / kLaneNumbers;
    return ce_.send(peer, slot(peer, to), message, count_[owner] * row_bytes, flag);
  }
  OnecatStatus pack_rows(const TwoShares& s) const {
    sum8_pack_rows_kernel<Step><<<s.rows[0] + s.rows[1], threads_, 0, stream_>>>(step_, s);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }
  OnecatStatus own_rows(const uint4* part, const uint4* second, uint4* out) const {
    sum8_own_rows_kernel<Step><<<count_[self_], threads_, 0, stream_>>>(step_, part, second, out, from_[self_]);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }
  OnecatStatus peer_rows(const TwoShares& s) const {
    sum8_peer_rows_kernel<Step><<<s.rows[0] + s.rows[1], threads_, 0, stream_>>>(step_, s);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  P2PGroup& g_;
  int self_;
  Step step_;
  cudaStream_t stream_;
  CeTriple ce_;
  int threads_;
  int from_[3], count_[3];
};

template <class Step>
OnecatStatus LargeSum<Step>::all_alike() const {
  const int next = ce_.next(), prev = ce_.prev();
  const TwoShares parts = shares(next, slot(self_, 2), prev, slot(self_, 3));
  SUM8_CHECK(pack_rows(parts));
  SUM8_CHECK(send(next, 1, parts.message[0], next, Flag::kPart));
  SUM8_CHECK(send(prev, 0, parts.message[1], prev, Flag::kPart));
  SUM8_CHECK(ce_.wait(Flag::kPart));
  uint4* const sums = rows_of(next);
  SUM8_CHECK(own_rows(slot(self_, 0), slot(self_, 1), sums));
  SUM8_CHECK(send(next, 3, sums, self_, Flag::kSum));
  SUM8_CHECK(send(prev, 2, sums, self_, Flag::kSum));
  SUM8_CHECK(ce_.wait(Flag::kSum));
  return peer_rows(parts);
}

template <class Step>
OnecatStatus LargeSum<Step>::as_narrow(int helper, int third) const {
  const TwoShares parts = shares(helper, slot(self_, 2), third, slot(self_, 3));
  SUM8_CHECK(pack_rows(parts));
  SUM8_CHECK(send(helper, 1, parts.message[0], helper, Flag::kPart));
  SUM8_CHECK(send(third, 0, parts.message[1], third, Flag::kPart));
  SUM8_CHECK(ce_.wait(helper, Flag::kPart));
  uint4* const sums = rows_of(helper);
  SUM8_CHECK(own_rows(slot(self_, 0), nullptr, sums));
  SUM8_CHECK(send(helper, 0, sums, self_, Flag::kSum));
  SUM8_CHECK(ce_.wait(Flag::kSum));
  return peer_rows(parts);
}

template <class Step>
OnecatStatus LargeSum<Step>::as_helper(int narrow, int third) const {
  const TwoShares sums_here = shares(third, slot(self_, 2), narrow, slot(self_, 0));
  TwoShares part = sums_here;
  part.rows[1] = 0;
  SUM8_CHECK(pack_rows(part));
  SUM8_CHECK(send(third, 1, part.message[0], third, Flag::kPart));
  // The narrow card's rows first: its link must not wait.
  SUM8_CHECK(ce_.wait(third, Flag::kMore));
  uint4* const joined = rows_of(third);
  sum8_join_rows_kernel<Step><<<count_[narrow], threads_, 0, stream_>>>(step_, slot(self_, 0), joined, from_[narrow]);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  SUM8_CHECK(send(narrow, 0, joined, narrow, Flag::kPart));
  SUM8_CHECK(ce_.wait(Flag::kPart));
  uint4* const sums = rows_of(narrow);
  SUM8_CHECK(own_rows(slot(self_, 3), slot(self_, 1), sums));
  SUM8_CHECK(send(narrow, 2, sums, self_, Flag::kSum));
  SUM8_CHECK(send(third, 2, sums, self_, Flag::kSum));
  SUM8_CHECK(ce_.wait(narrow, Flag::kSum));
  SUM8_CHECK(send(third, 3, slot(self_, 0), narrow, Flag::kMore));
  SUM8_CHECK(ce_.wait(third, Flag::kSum));
  return peer_rows(sums_here);
}

template <class Step>
OnecatStatus LargeSum<Step>::as_third(int narrow, int helper) const {
  const TwoShares parts = shares(helper, slot(self_, 2), narrow, slot(self_, 3));
  SUM8_CHECK(pack_rows(parts));
  SUM8_CHECK(send(helper, 0, parts.message[1], narrow, Flag::kMore));
  SUM8_CHECK(send(helper, 3, parts.message[0], helper, Flag::kPart));
  SUM8_CHECK(ce_.wait(Flag::kPart));
  uint4* const sums = rows_of(narrow);
  SUM8_CHECK(own_rows(slot(self_, 0), slot(self_, 1), sums));
  // The link into the narrow card is still busy with the helper's sums.
  SUM8_CHECK(send(helper, 2, sums, self_, Flag::kSum));
  SUM8_CHECK(send(narrow, 3, sums, self_, Flag::kSum));
  SUM8_CHECK(ce_.wait(helper, Flag::kSum));
  SUM8_CHECK(ce_.wait(helper, Flag::kMore));
  return peer_rows(parts);
}

// PCIe lanes of a card, 0 if the system does not tell.
int pcie_lanes(int32_t device) {
  char bus[32] = {}, path[96] = {};
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  unsigned domain = 0, number = 0, slot = 0;
  if (std::sscanf(bus, "%x:%x:%x", &domain, &number, &slot) != 3) return 0;
  std::snprintf(path, sizeof path, "/sys/bus/pci/devices/%04x:%02x:%02x.0/current_link_width", domain, number, slot);
  std::FILE* f = std::fopen(path, "r");
  if (f == nullptr) return 0;
  int lanes = 0;
  if (std::fscanf(f, "%d", &lanes) != 1) lanes = 0;
  std::fclose(f);
  return lanes;
}

}  // namespace

int32_t find_light_rank(const int32_t* devices, int32_t world_size) {
  if (world_size != 3) return -1;
  int lanes[3];
  for (int r = 0; r < 3; ++r) lanes[r] = pcie_lanes(devices[r]);
  for (int r = 0; r < 3; ++r) {
    if (lanes[r] > 0 && lanes[r] < lanes[next_of(r)] && lanes[r] < lanes[prev_of(r)]) return r;
  }
  return -1;
}

bool sum8_fits(const P2PGroup& g, int32_t width) {
  return g.world_size == 3 && g.all_p2p && width > 0 && width % kTileNumbers == 0 && width <= 1024 * kLaneNumbers;
}

bool sum8_fits(const P2PGroup& g, const OnecatCommRmsNormDesc& d) {
  const uintptr_t bits = reinterpret_cast<uintptr_t>(d.hidden_inout) | reinterpret_cast<uintptr_t>(d.residual_inout) |
                         reinterpret_cast<uintptr_t>(d.norm_weight);
  return sum8_fits(g, d.hidden_size) && (bits & 15u) == 0u && d.k16_output == nullptr && !d.recv_only;
}

namespace {

// Rows of `step.width` numbers. The small exchange cuts each into `pieces`, one per block, so that fewer warps share an SM. A norm needs its
// row in one piece.
template <class Step>
OnecatStatus sum_rows(OnecatComm comm, const Step& step, int rows_in_all, int pieces, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const int self = comm->rank, width = step.width;
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  // A recorded graph cannot count epochs on the host, so there everything goes through the small exchange.
  const bool engines = CeTriple::fits(g, self, cu_stream);
  const int ce_rows = 3 * static_cast<int>(kStageSlotBytes / (static_cast<size_t>(width) + width / kLaneNumbers));
  const int push_rows = std::min(kPushRows, static_cast<int>(kRing3StagePacks) / (width / kTileNumbers * kPlaces * kTilePacks));
  for (int first = 0, rows = 0; first < rows_in_all; first += rows) {
    rows = rows_in_all - first;
    if (engines && rows > kPushRows) {
      rows = std::min(rows, ce_rows);
      SUM8_CHECK(LargeSum<Step>(g, self, step.from(first), rows, cu_stream).run());
      continue;
    }
    rows = std::min(rows, push_rows);
    const PushParams p{{g.ll_ar_buf[0][0], g.ll_ar_buf[0][1], g.ll_ar_buf[0][2]}, g.ll_ar_counter[self], self, g.light_rank};
    Step part = step.from(first);
    part.width = width / pieces;
    sum8_push_kernel<Step><<<rows * pieces, part.width / kLaneNumbers, 0, cu_stream>>>(part, p);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

}  // namespace

OnecatStatus p2p_all_reduce_rms_norm_q8(OnecatComm comm, const OnecatCommRmsNormDesc& d, OnecatStream stream) {
  const NormStep step{static_cast<uint4*>(d.hidden_inout), static_cast<uint4*>(d.residual_inout), static_cast<const uint4*>(d.norm_weight),
                      d.hidden_size, d.eps, d.gemma_style ? 1.0f : 0.0f};
  return sum_rows(comm, step, d.num_tokens, 1, stream);
}

int sum8_pieces(int32_t width) { return width / kTileNumbers % 2 == 0 ? 2 : 1; }

OnecatStatus p2p_all_reduce_q8(OnecatComm comm, const OnecatCommSumDesc& d, int pieces, OnecatStream stream) {
  const auto* more = static_cast<const uint4*>(d.more);
  auto* out = static_cast<uint4*>(d.out);
  if (d.part_fp32) return sum_rows(comm, PlainStep<true>{d.part, more, out, d.hidden_size}, d.num_tokens, pieces, stream);
  return sum_rows(comm, PlainStep<false>{d.part, more, out, d.hidden_size}, d.num_tokens, pieces, stream);
}

namespace {

template <class Step>
void preload_kernels() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, sum8_push_kernel<Step>);
  (void)cudaFuncGetAttributes(&attr, sum8_pack_rows_kernel<Step>);
  (void)cudaFuncGetAttributes(&attr, sum8_join_rows_kernel<Step>);
  (void)cudaFuncGetAttributes(&attr, sum8_own_rows_kernel<Step>);
  (void)cudaFuncGetAttributes(&attr, sum8_peer_rows_kernel<Step>);
}

}  // namespace

void preload_comm_sum8_module() {
  preload_kernels<NormStep>();
  preload_kernels<PlainStep<false>>();
  preload_kernels<PlainStep<true>>();
}

}  // namespace onecat::comm
