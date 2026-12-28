// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Pure C ABI: matrices of FP8 or FP6 codes in tiles, times FP16 or INT8 inputs.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- FP8 E4M3 or FP6 E2M3 with one power-of-two scale per row and 32 columns, in tiles ----
// A matrix [n, k] is cut into blocks of 32 rows x 64 columns, [n/32][k/64] of them, 2112 or 1600
// bytes each: 2048 codes and 64 exponents. In files a block holds its codes row by row, then
// two biased exponents (E8M0) per row, one for columns 0-31 and one for 32-63. Four E2M3 codes
// take three bytes, the first one the lowest bits; a code is worth up to 7.5 (0x1F).
// onecat_gemm_fp8_tiles_prepare puts them into the order of this card's tensor cores, in
// place and exactly once. Scales must lie between 2^-30 and 2^-1, for E2M3 2^-28 and 2^1.
#define ONECAT_FP8_TILE_ROWS 32
#define ONECAT_FP8_TILE_COLS 64
#define ONECAT_FP8_TILE_BYTES 2112
#define ONECAT_FP6_TILE_BYTES 1600
#define ONECAT_FP8_TILES_MAX_PARTS 6

typedef enum OnecatFp8TilesOp {
  ONECAT_FP8_TILES_PLAIN = 0,     // Every row is an output
  ONECAT_FP8_TILES_SWIGLU = 1,    // silu(rows 0-15 of a tile) * rows 16-31
  ONECAT_FP8_TILES_PAIR_SUM = 2   // Rows 0-15 + rows 16-31: a matrix as the sum of two
} OnecatFp8TilesOp;

typedef enum OnecatFp8TilesCode {
  ONECAT_FP8_TILES_E4M3 = 0,      // ONECAT_FP8_TILE_BYTES per block
  ONECAT_FP8_TILES_E2M3 = 1,      // ONECAT_FP6_TILE_BYTES per block
  // The 2048 codes of a block alone, one scale per 32 rows and 32 columns in `scales`: what
  // onecat_gemm_fp8_tiles_from_rows makes. Up to 256 tokens, SM80 only.
  ONECAT_FP8_TILES_E4M3_BLOCK32 = 2
} OnecatFp8TilesCode;

typedef struct OnecatFp8TilesPart {
  const void* input;              // [m, k] FP16, 16B aligned
  const void* tiles;              // Prepared blocks, 16B aligned
  void* output;                   // [m, n], or [m, n / 2] for pairs of rows
  int64_t input_stride;           // Elements, % 8 == 0 (0 = k)
  int64_t output_stride;          // Elements (0 = outputs)
  int32_t n;                      // Rows, % 32 == 0
  int32_t k;                      // Columns, % 64 == 0
  OnecatFp8TilesOp op;
  OnecatDtype out_dtype;          // ONECAT_DTYPE_FP16 or ONECAT_DTYPE_FP32
  int32_t add_to_output;          // Nonzero: on top of what the FP16 output holds
  OnecatFp8TilesCode code;        // Of its tiles; the parts of a launch may differ, but
                                  // E4M3_BLOCK32 only goes with itself
  const void* scales;             // E4M3_BLOCK32: [n / 32, k / 32] FP32, 8B aligned
} OnecatFp8TilesPart;

typedef struct OnecatGemmFp8TilesDesc {
  OnecatFp8TilesPart parts[ONECAT_FP8_TILES_MAX_PARTS];
  int32_t num_parts;
  int32_t m;                      // Tokens
} OnecatGemmFp8TilesDesc;

// All parts in one launch: no part may read what another one writes.
OnecatStatus onecat_gemm_fp8_tiles(const OnecatGemmFp8TilesDesc* desc,
                                   OnecatStream stream);
OnecatStatus onecat_gemm_fp8_tiles_prepare(void* tiles, int32_t n, int32_t k,
                                           OnecatFp8TilesCode code,
                                           OnecatStream stream);

// The codes of a matrix in ONECAT_LAYOUT_FP8_BLOCK32, row by row, as tiles in the order of the
// tensor cores (ONECAT_LAYOUT_FP8_BLOCK32_TILES), n * k bytes in another place. Its scales stay as
// they are.
OnecatStatus onecat_gemm_fp8_tiles_from_rows(const void* codes, void* tiles, int32_t n, int32_t k,
                                             OnecatStream stream);

// ---- E2M3 tiles times INT8 inputs, for steps of many tokens ----
// The matrices of onecat_gemm_fp8_tiles about twice as fast, with inputs rounded to INT8: one unit
// per token and `input_columns` columns, a 127th of the largest value there or of twice the
// token's RMS value if that is more, and never less than half of the unit before. The outputs of
// usual matrices are off by about 1.5% of their size (RMS). Matrices and inputs are unpacked into
// work memory first; steps that need the same matrix soon again can leave it there. Outputs and
// their strides take whole 16 bytes. SM80 only.
#define ONECAT_FP8_TILES_INT8_MAX_K 8192

typedef struct OnecatFp8TilesInt8Part {
  void* weights;            // Room for the matrix, 16B aligned
  void* codes;              // Room for the input, 16B aligned; parts with the same input may share it
  int32_t weights_ready;    // Nonzero: an earlier launch has left this matrix in `weights`
  int32_t input_columns;    // 64, 128, 256 or 512
} OnecatFp8TilesInt8Part;

typedef struct OnecatGemmFp8TilesInt8Desc {
  OnecatGemmFp8TilesDesc base;  // All matrices E2M3, k <= ONECAT_FP8_TILES_INT8_MAX_K
  OnecatFp8TilesInt8Part parts[ONECAT_FP8_TILES_MAX_PARTS];
} OnecatGemmFp8TilesInt8Desc;

// Bytes of `weights` for a matrix [n, k] and of `codes` for m tokens of its input.
OnecatStatus onecat_gemm_fp8_tiles_int8_bytes(int32_t n, int32_t k, int32_t m,
                                              int32_t input_columns, size_t* weight_bytes,
                                              size_t* code_bytes);
OnecatStatus onecat_gemm_fp8_tiles_int8(const OnecatGemmFp8TilesInt8Desc* desc,
                                        OnecatStream stream);

#ifdef __cplusplus
}
#endif
