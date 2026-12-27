// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Attention: from picked positions to the numbers of the context rows that a token reads, with a
// cache on the card for rows that lie in CPU RAM, and copies of rows between places of a bank.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include "mla_sparse_common.cuh"

namespace onecat::mla_sparse {

using Place = unsigned long long;
constexpr int kWays = 8;

// Where the rows of pages lie. Those of the first blocks are on the card, all others in CPU RAM, and the programs use
// copies of these on the card: a mirror of all of them, or a cache of those that recent steps wanted.
struct RowTiers {
  int32_t card_rows;  // rows of pages from here on lie in RAM,
  int32_t to_ram;     // this many rows further
  int32_t to_mirror;  // from a row in RAM to its copy, 0 without a mirror
  // Sets of kWays places. A place is {step that last wanted it, tag of its row} as one number, so the smallest number
  // of a set is its oldest place.
  Place* places;      // [sets][kWays], NULL without a cache
  int2* missed;       // [sets * kWays] {row in RAM, row of its place} that the step at hand has to fetch
  uint32_t* state;    // {the next step, the step at hand, rows missed in an even step, in an odd one}
  int32_t set_shift;  // 32 - log2(sets)
  int32_t first;      // row of the first place
  uint32_t to_tag;    // from a row in RAM to its tag: groups of banks that take turns have different ones
};

enum class Use {
  kRead,        // a row without a place takes the oldest one of its set and joins the list of rows to fetch
  kFirstWrite,  // the same without that list: whoever writes the row fills its place in every bank of the group
  kLaterWrite,  // only looks
};

// The first place of the set that a row can be in.
__device__ __forceinline__ uint32_t set_of(const RowTiers& t, uint32_t tag) {
  return (tag * 2654435761u >> t.set_shift) * kWays;
}

// The row of the copy on the card, or the row itself if it has none: a step never takes a place from itself.
template <Use kUse>
__device__ __forceinline__ int32_t cached_row(const RowTiers& t, int32_t row, uint32_t step) {
  const uint32_t tag = static_cast<uint32_t>(row) + t.to_tag;
  const uint32_t set = set_of(t, tag);
  const Place wanted = static_cast<Place>(step) << 32 | tag;
  volatile Place* const places = t.places + set;
  // An exchange that fails means that the place now belongs to this step, so this ends after a few rounds. Every thread
  // goes for the oldest place it sees, so no row gets two.
  for (;;) {
    Place oldest = ~0ull, known = 0ull;
    uint32_t oldest_at = 0u, known_at = kWays;
    for (uint32_t w = 0; w < kWays; ++w) {
      const Place place = places[w];
      if (static_cast<uint32_t>(place) == tag) {
        known = place;
        known_at = w;
      }
      if (place < oldest) {
        oldest = place;
        oldest_at = w;
      }
    }
    if (known_at < kWays) {
      if (kUse == Use::kLaterWrite || known == wanted || atomicCAS(t.places + set + known_at, known, wanted) == known) {
        return t.first + static_cast<int32_t>(set + known_at);
      }
    } else if (kUse == Use::kLaterWrite || static_cast<uint32_t>(oldest >> 32) == step) {
      return row;
    } else if (atomicCAS(t.places + set + oldest_at, oldest, wanted) == oldest) {
      const int32_t place = t.first + static_cast<int32_t>(set + oldest_at);
      if (kUse == Use::kRead) t.missed[atomicAdd(t.state + 2 + (step & 1u), 1u)] = make_int2(row, place);
      return place;
    }
  }
}

// The row to read for a row of the pages.
__device__ __forceinline__ int32_t readable_row(const RowTiers& t, int32_t row, uint32_t step) {
  if (row < t.card_rows) return row;
  row += t.to_ram;
  if (t.to_mirror != 0) return row + t.to_mirror;
  return t.places != nullptr ? cached_row<Use::kRead>(t, row, step) : row;
}

struct RowListParams {
  const int32_t *picks, *block_table, *state_slots, *token_to_seq, *positions;
  int32_t* lists;  // [tokens][stride]
  int4* counts;    // [tokens] {entries of the ring, entries in pairs behind them, all entries behind them, 0}
  int32_t top_k, picks_stride, stride, max_blocks, block_shift;
  FineRows fine;
  int32_t fine_last;            // of the later positions, those less than this many before the token come in pairs
  int32_t ring_base, ring_len;  // 0: the lists have no entries for a ring
  RowTiers tiers;
};

// One token per CTA. A list has the pairs of the ring right before entry kRingEntries, oldest first, then the pairs of
// the picks that have one, then the other picks, both in the order of the picks.
__global__ __launch_bounds__(256) void mla_sparse_row_list_kernel(RowListParams p) {
  constexpr int kOwn = kMaxPicks / 256;
  __shared__ int32_t part[8];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = __ldg(p.token_to_seq + tok), pos = __ldg(p.positions + tok);
  const int32_t slot = seq >= 0 ? __ldg(p.state_slots + seq) : -1;
  int32_t* const list = p.lists + static_cast<int64_t>(tok) * p.stride;
  const int32_t lead = p.ring_len > 0 ? kRingEntries : 0;
  const int32_t in_ring = lead > 0 && slot >= 0 && pos >= 0 ? 2 * min(pos + 1, kRingEntries / 2) : 0;
  if (tid >= kRingEntries - in_ring) {
    const int32_t at = pos - (kRingEntries - 1 - tid) / 2;
    list[tid] = p.ring_base + 2 * (slot * p.ring_len + at % p.ring_len) + (tid & 1);
  }

  // How many positions the token may read, and from which one on they have a fine half in the ring of the slot.
  const uint32_t readable = seq >= 0 && pos >= 0 ? min(pos + 1, p.max_blocks << p.block_shift) : 0;
  const int32_t in_fine_ring = pos - p.fine_last;
  const int32_t* const table = p.block_table + static_cast<int64_t>(seq) * p.max_blocks;
  const int32_t* const picks = p.picks + static_cast<int64_t>(tok) * p.picks_stride + kOwn * tid;
  const uint32_t step = p.tiers.places != nullptr ? p.tiers.state[0] : 0u;
  if (p.tiers.places != nullptr && tok == 0 && tid == 0) p.tiers.state[1] = step;
  int32_t row[kOwn], fine[kOwn], mine = 0;  // pairs in the low half, other rows in the high one
#pragma unroll
  for (int i = 0; i < kOwn; ++i) {
    const int32_t at = kOwn * tid + i < p.top_k ? __ldg(picks + i) : -1;
    const int32_t block = static_cast<uint32_t>(at) < readable ? __ldg(table + (at >> p.block_shift)) : -1;
    row[i] = (block << p.block_shift) + (at & ((1 << p.block_shift) - 1));
    fine[i] = slot >= 0 && (at < p.fine.first || at > in_fine_ring) ? p.fine.row(slot, at) : -1;
    if (block < 0) row[i] = fine[i] = -1;
    row[i] = readable_row(p.tiers, row[i], step);
    mine += (fine[i] >= 0) + ((row[i] >= 0 && fine[i] < 0) << 16);
  }
  int32_t before = mine;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int32_t other = __shfl_up_sync(0xFFFFFFFFu, before, d);
    if (lane >= d) before += other;
  }
  if (lane == 31) part[warp] = before;
  before -= mine;
  __syncthreads();
  int32_t all = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (w == warp) before += all;
    all += part[w];
  }
  const int32_t paired = 2 * (all & 0xFFFF);
  int32_t to_pair = lead + 2 * (before & 0xFFFF), to_one = lead + paired + (before >> 16);
#pragma unroll
  for (int i = 0; i < kOwn; ++i) {
    if (fine[i] >= 0) {
      list[to_pair] = row[i];
      list[to_pair + 1] = fine[i];
      to_pair += 2;
    } else if (row[i] >= 0) {
      list[to_one++] = row[i];
    }
  }
  if (tid == 0) p.counts[tok] = make_int4(in_ring, paired, paired + (all >> 16), 0);
}

// Block (x, y): row x of run y = {first source row, first target row, rows}, 16 bytes per thread.
__global__ __launch_bounds__(20) void mla_sparse_row_copy_kernel(RowBank bank, const int32_t* runs) {
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t x = static_cast<int32_t>(blockIdx.x);
  const int32_t* const run = runs + 3 * static_cast<int64_t>(blockIdx.y);
  if (x >= __ldg(run + 2)) return;
  const int64_t from = static_cast<int64_t>(__ldg(run)) + x, to = static_cast<int64_t>(__ldg(run + 1)) + x;
  if (tid < 16) bank.latent[to * 16 + tid] = bank.latent[from * 16 + tid];
  else bank.rotary[to * 4 + tid - 16] = bank.rotary[from * 4 + tid - 16];
  if (tid == 0) bank.scales[to] = bank.scales[from];
}

struct BlockCopyParams {
  const OnecatKvBlockArray* arrays;
  const int32_t *src, *dst;
};

// Block (x, y): pair x in array y, 16 bytes per thread and turn.
__global__ __launch_bounds__(256) void kv_block_copy_many_kernel(BlockCopyParams p) {
  const OnecatKvBlockArray a = p.arrays[blockIdx.y];
  const auto start = [&](int32_t block) {
    const int64_t further = block >= a.jump_from ? a.jump_bytes : 0;
    return reinterpret_cast<uint4*>(static_cast<uint8_t*>(a.base) + static_cast<int64_t>(block) * a.bytes_per_block +
                                    further);
  };
  const uint4* const from = start(__ldg(p.src + blockIdx.x));
  uint4* const to = start(__ldg(p.dst + blockIdx.x));
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < a.bytes_per_block / 16; i += 256) to[i] = from[i];
}

struct RowDropParams {
  const int32_t* blocks;
  int32_t num_blocks, block_size, num_groups, ram_rows;
  RowTiers tiers;  // of group 0
};

// Rows that changed without the write program lose their places in the cache, in every group. One of them per thread.
__global__ __launch_bounds__(256) void mla_sparse_row_drop_kernel(RowDropParams p) {
  const int64_t i = 256ll * blockIdx.x + threadIdx.x, per_block = static_cast<int64_t>(p.num_groups) * p.block_size;
  if (i >= p.num_blocks * per_block) return;
  const int32_t in_block = static_cast<int32_t>(i % per_block);
  const int32_t row = __ldg(p.blocks + i / per_block) * p.block_size + in_block % p.block_size;
  if (row < p.tiers.card_rows) return;
  const uint32_t tag = static_cast<uint32_t>(row + p.tiers.to_ram) + p.tiers.to_tag +
                       static_cast<uint32_t>(in_block / p.block_size) * static_cast<uint32_t>(p.ram_rows);
  volatile Place* const places = p.tiers.places + set_of(p.tiers, tag);
  for (int w = 0; w < kWays; ++w) {
    if (static_cast<uint32_t>(places[w]) == tag) places[w] = 0ull;
  }
}

constexpr int kMaxBanks = 8;

struct RowFetchParams {
  RowBank banks[kMaxBanks];  // of the layers with the same picks
  const int2* missed;        // like RowTiers
  uint32_t* state;
};

// Block (x, y) copies every x-th group of 8 missed rows of bank y, a row per warp. Block (0, 0) opens the next step.
__global__ __launch_bounds__(256) void mla_sparse_row_fetch_kernel(RowFetchParams p) {
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  RowBank bank = p.banks[0];
#pragma unroll
  for (int i = 1; i < kMaxBanks; ++i) {
    if (blockIdx.y == static_cast<unsigned>(i)) bank = p.banks[i];
  }
  const uint32_t step = p.state[1];
  const int32_t rows = static_cast<int32_t>(p.state[2 + (step & 1u)]);
  for (int32_t i = 8 * static_cast<int32_t>(blockIdx.x) + warp; i < rows; i += 8 * static_cast<int32_t>(gridDim.x)) {
    const int2 row = __ldg(p.missed + i);
    const int64_t from = row.x, to = row.y;
    if (lane < 16) bank.latent[to * 16 + lane] = bank.latent[from * 16 + lane];
    else if (lane < 20) bank.rotary[to * 4 + lane - 16] = bank.rotary[from * 4 + lane - 16];
    else if (lane == 20) bank.scales[to] = bank.scales[from];
  }
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
    p.state[0] = step + 1u;
    p.state[2 + (~step & 1u)] = 0u;
  }
}

}  // namespace onecat::mla_sparse
