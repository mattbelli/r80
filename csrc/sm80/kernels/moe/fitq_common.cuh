// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 1.0 SM80 shared constants, workspace math & dispatch ABI.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
#pragma once

#include "onecat/ops_moe.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace onecat::fitq {

// Experts per token of each served hidden width, 0 for widths without kernels.
__host__ __device__ constexpr int served_top_k(int64_t hidden) {
  return hidden == 5120 ? 6 : hidden == 6144 ? 8 : 0;
}

// Calls `launch` with the served hidden width as a compile-time constant.
template <class Launch>
OnecatStatus with_hidden(int64_t hidden, Launch&& launch) {
  return hidden == 6144 ? launch(std::integral_constant<int, 6144>{})
                        : launch(std::integral_constant<int, 5120>{});
}

inline bool served_intermediate(int64_t n) {
  return n == 512 || n == 640 || n == 768;
}

// The same for the expert width of one rank.
template <class Launch>
OnecatStatus with_intermediate(int64_t n, Launch&& launch) {
  return n == 512   ? launch(std::integral_constant<int, 512>{})
         : n == 640 ? launch(std::integral_constant<int, 640>{})
                    : launch(std::integral_constant<int, 768>{});
}

// Rows of one expert that a block multiplies, in small and in large steps.
constexpr int kDecodeTileRows = 8;
constexpr int kPrefillTileRows = 64;

// One warp prepares 512 columns of a gate/up operand.
constexpr int operand_threads(int hidden) { return 32 * (hidden / 512); }

constexpr int64_t kMaxExperts = 4096;

enum class Code : int32_t {
  kT2 = 0,
  kT2p5 = 1,
  kT3 = 2,
  kT3p5 = 3,
  kT4 = 4,
  kT5 = 5,
  kT6 = 6,
  // FITQ 2.0. Its fq3p5 and fq4 are the codes t3p5 and t4.
  kFq2 = 7,
  kFq2p5 = 8,
  kFq3 = 9,
  // Every trellis pointer carries the id of its own code: experts of one layer may differ.
  kPerExpert = 10,
  kCount = 11,
};

// The byte above these bits of a trellis pointer holds the code id, and in its upper half by how many
// blocks of 128 intermediate values this rank's part of the expert is narrower than the launch.
constexpr int kPointerBits = 56;

__device__ __forceinline__ Code tagged_code(int64_t pointer) {
  return static_cast<Code>(static_cast<uint64_t>(pointer) >> kPointerBits & 15);
}

__device__ __forceinline__ int missing_blocks(int64_t pointer) {
  return static_cast<int>(static_cast<uint64_t>(pointer) >> (kPointerBits + 4));
}

__device__ __forceinline__ const void* untagged(int64_t pointer) {
  return reinterpret_cast<const void*>(pointer & ((int64_t{1} << kPointerBits) - 1));
}

enum class ActMode : int32_t {
  kPerRowI8 = 0,
  kPerBlock128I8 = 1,
};

struct RouteLayout {
  static constexpr int64_t kHeader = 4;
  __host__ __device__ static constexpr int64_t sorted_offset() {
    return kHeader;
  }
  __host__ __device__ static constexpr int64_t tiles_offset(
      int64_t assignments) {
    return kHeader + ((assignments + 3) / 4) * 4;
  }
  __host__ __device__ static constexpr int64_t position_offset(
      int64_t assignments) {
    return tiles_offset(assignments) + 4 * assignments;
  }
  __host__ __device__ static constexpr int64_t ints(int64_t assignments) {
    return position_offset(assignments) + assignments;
  }
};

__host__ __device__ constexpr int64_t align16(int64_t n) {
  return (n + 15) & ~int64_t(15);
}

__host__ __device__ constexpr int64_t op_row_bytes(int64_t k) {
  return align16(k + (k / 128) * 8);
}

inline bool checked_add(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b) {
    return false;
  }
  *out = a + b;
  return true;
}

inline bool checked_mul(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0 ||
      (b != 0 && a > std::numeric_limits<int64_t>::max() / b)) {
    return false;
  }
  *out = a * b;
  return true;
}

inline bool served_shape(int64_t hidden, int64_t intermediate) {
  return served_top_k(hidden) != 0 &&
         served_intermediate(intermediate);
}

inline bool served_rot_in_gu(int64_t rot_in) {
  return rot_in == 128 || rot_in == 256 || rot_in == 512 || rot_in == 1024;
}

// Where an operand row of down keeps the factor and the addend (two uint32) that turn its sums into
// 16-bit words: word = high half of sum * factor + addend.
__host__ __device__ constexpr int64_t word_fit_offset(int64_t inputs) { return inputs + 8; }

// Of a step that calls itself small (is_decode).
constexpr int64_t kSmallStepTokens = 64;

// Small steps of experts with codes of their own run in one launch (fitq_flow.cuh).
inline bool in_one_launch(int64_t tokens, int64_t hidden, bool is_decode, int32_t code) {
  return is_decode && tokens <= kSmallStepTokens && served_top_k(hidden) != 0 &&
         code == static_cast<int32_t>(Code::kPerExpert);
}

// The inputs of gate and up, then their results. After that the inputs of down take the place of the
// former, and its results that of the latter.
struct WorkspacePlan {
  int64_t gu_op_bytes = 0;
  int64_t gu_out_off = 0;
  int64_t dn_op_bytes = 0;
  int64_t dn_out_off = 0;
  int64_t unscale_off = 0;
  int64_t table_off = 0;
  int64_t total_bytes = 0;

  // gate_up_rows: one per token if gate and up of all experts share their inputs, else two per
  // assignment. down_bytes: of one result of down, 2 or 4.
  static bool make(int64_t assignments, int64_t gate_up_rows, int64_t hidden, int64_t intermediate,
                   int64_t down_bytes, WorkspacePlan* out) {
    const int64_t gu_row = op_row_bytes(hidden);
    const int64_t dn_row = op_row_bytes(intermediate);
    int64_t a2 = 0, gu_op_raw = 0, gu_out_raw = 0, dn_op_raw = 0, dn_out_raw = 0;
    int64_t gu_tot = 0, dn_tot = 0, unscale_raw = 0, table_raw = 0;
    int64_t scratch_unscale = 0, total = 0;
    if (!checked_mul(assignments, 2, &a2) ||
        !checked_mul(gate_up_rows, gu_row, &gu_op_raw) ||
        !checked_mul(a2, intermediate * 4, &gu_out_raw) ||
        !checked_mul(assignments, dn_row, &dn_op_raw) ||
        !checked_mul(assignments, hidden * down_bytes, &dn_out_raw)) {
      return false;
    }
    const int64_t gu_op = align16(gu_op_raw);
    const int64_t gu_out = align16(gu_out_raw);
    const int64_t dn_op = align16(dn_op_raw);
    const int64_t dn_out = align16(dn_out_raw);
    const int64_t gu_out_off = std::max(gu_op, dn_op);  // still read while the inputs of down appear
    if (!checked_add(gu_out_off, gu_out, &gu_tot) ||
        !checked_add(dn_op, dn_out, &dn_tot)) {
      return false;
    }
    const int64_t scratch = std::max(gu_tot, dn_tot);
    int64_t a3 = 0;
    if (!checked_mul(assignments, 3, &a3) ||
        !checked_mul(a3, 4, &unscale_raw) ||
        !checked_mul(RouteLayout::ints(assignments), 4, &table_raw)) {
      return false;
    }
    const int64_t unscale = align16(unscale_raw);
    const int64_t table = align16(table_raw);
    if (!checked_add(scratch, unscale, &scratch_unscale) ||
        !checked_add(scratch_unscale, table, &total)) {
      return false;
    }
    *out = WorkspacePlan{gu_op, gu_out_off, dn_op, dn_op, scratch, scratch_unscale,
                         total};
    return true;
  }
};

// The plan of a step with a launch for each part of the work, or false if its size overflows. Experts
// with codes of their own then leave the results of down in 16 bits.
inline bool plan_step(int64_t tokens, int64_t top_k, int64_t hidden, int64_t intermediate,
                      int32_t down_code, bool shared_gate_up, WorkspacePlan* out) {
  int64_t assignments = 0;
  if (!checked_mul(tokens, top_k, &assignments) || assignments > std::numeric_limits<int>::max()) {
    return false;
  }
  const bool words = down_code == static_cast<int32_t>(Code::kPerExpert);
  return WorkspacePlan::make(assignments, shared_gate_up ? tokens : 2 * assignments, hidden,
                             intermediate, words ? 2 : 4, out);
}

namespace detail {

// The inputs of gate and up are cut into so many parts with blocks of their own. Small steps
// need more blocks to fill the SMs; larger decode steps already saturate all SMs with fewer
// splits, cutting split-K partial-sum traffic and atomic contention.
constexpr int64_t kFewTokens = 8;
constexpr int64_t kMidTokens = 16;
constexpr int flow_parts(int64_t tokens) {
  return tokens <= kFewTokens ? 4 : tokens <= kMidTokens ? 2 : 1;
}

// Where the one launch keeps an input among the 64 of a stage: by its place within the four of a
// trellis state, then by tile. Byte 16 t + 4 s + i lies at 16 s + 4 t + i.
__host__ __device__ constexpr int flow_place(int input) {
  return (input & ~60) | (input & 12) << 2 | (input & 48) >> 2;
}

// Behind a row of inputs in bytes: their sum, and what one of their units is worth.
struct alignas(8) FlowInputFit {
  float sum, scale;
};

// Up to 8 rows of one expert.
struct alignas(16) FlowTile {
  int expert, first, rows;  // first: the position of its first row
  int done;                 // blocks of gate and up that have finished
  int64_t gate, up;         // tagged trellises
  uint64_t tokens;          // of the rows, a byte each
  uint32_t open;            // rows whose inputs of down are there; above 8 bits the tile's place on the list
  int unused;
};

// A tile whose inputs of down are there: the tagged trellis of down, and the address of the sizes of
// its outputs with the tile's first position and rows above it. Neither word is 0 then.
struct alignas(16) FlowOpened {
  int64_t trellis, sizes;

  static constexpr int kAddressBits = 49, kRowsBits = 4;
  __device__ static __forceinline__ int64_t pack(int64_t address, int first, int rows) {
    return address | int64_t(first << kRowsBits | rows) << kAddressBits;
  }
  __device__ __forceinline__ const __half* sizes_at() const {
    return reinterpret_cast<const __half*>(sizes & ((int64_t{1} << kAddressBits) - 1));
  }
  __device__ __forceinline__ int rows() const { return static_cast<int>(sizes >> kAddressBits) & ((1 << kRowsBits) - 1); }
  __device__ __forceinline__ int first() const { return static_cast<int>(sizes >> (kAddressBits + kRowsBits)); }
};

// Its workspace. All of it is in use at the same time.
struct FlowPlan {
  int64_t table = 0, tiles = 0, opened = 0, in = 0, down_in = 0, sums = 0, out = 0, total_bytes = 0;

  // For at most kSmallStepTokens tokens, so nothing can overflow.
  static FlowPlan make(int64_t tokens, int64_t top_k, int64_t hidden, int64_t intermediate) {
    const int64_t assignments = tokens * top_k;
    FlowPlan p;
    const auto take = [&p](int64_t bytes) {
      const int64_t at = p.total_bytes;
      p.total_bytes += (bytes + 127) & ~int64_t(127);
      return at;
    };
    p.table = take(RouteLayout::ints(assignments) * 4);
    p.tiles = take(assignments * int64_t(sizeof(FlowTile)));
    p.opened = take(assignments * int64_t(sizeof(FlowOpened)));
    p.in = take(tokens * op_row_bytes(hidden));
    p.down_in = take(assignments * op_row_bytes(intermediate));
    p.sums = take(assignments * 2 * flow_parts(tokens) * intermediate * 4);
    p.out = take(assignments * hidden * 4);
    return p;
  }
};

struct FlowParams {
  const int64_t* pointers;
  int* header;             // tiles, and how many of them have opened
  FlowTile* tiles;
  FlowOpened* opened;      // in the order in which they opened
  unsigned char* in;       // [token] inputs of gate and up in bytes and their fit
  int* sums;               // [position][gate, up][part][columns]
  unsigned char* down_in;  // [position] the same for down
  float* out;              // [position] results of down before the last rotation
  float gate_up_unit, down_unit, swiglu_limit;
  int max_tiles;
};

struct GemmParams {
  const int* table;
  int64_t assignments;
  const int64_t* pointers;
  const unsigned char* operand;
  const float* unscale;
  float* out;
  float unit;
  int first_proj;
  bool shared_op;
};

template <Code C>
OnecatStatus dispatch_gemm(int hidden, int intermediate, int projs, int stride_projs,
                           bool is_decode, bool is_block, const GemmParams& p,
                           int64_t max_tiles, int dev, cudaStream_t stream);

// The same for tagged pointers: fq2, fq2p5, fq3, t3p5 and t4 in any mixture. Needs one gate/up
// operand per token and leaves the results of down as 16-bit words.
OnecatStatus dispatch_mixed_gemm(int hidden, int intermediate, bool down, bool is_block,
                                 const GemmParams& p, int64_t max_tiles, int dev, cudaStream_t stream);

// Gate, up, the activation and down of a small step in one launch.
OnecatStatus launch_flow(int64_t tokens, int hidden, int intermediate, const FlowParams& f, cudaStream_t stream);

}  // namespace detail
}  // namespace onecat::fitq
