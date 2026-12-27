// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Capability-Family SM70 C ABI: MLA Window Ring,
// Per-64-Group INT8 Paged Latent KV, DCP-Sharded HMMA884 Indexer & Candidate
// Pruning, and DCP-Sharded INT8 MLA Attention + LSE/InvRoPE Combine.
#ifndef ONECAT_OPS_ATTENTION_MLA_H
#define ONECAT_OPS_ATTENTION_MLA_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- Sliding Window FP16 Ring Prep & Prefill Tail Commit ----

typedef struct OnecatMlaRingPrepDesc {
  void* q_inout;                   // [num_tokens, num_q_heads, head_dim] FP16
  const void* kv_raw_fp16;         // [num_tokens, 512] FP16 (may alias kv_normed_out_fp16)
  const void* kv_norm_w_fp16;      // [512] FP16
  void* kv_normed_out_fp16;        // Optional [num_tokens, 512] FP16
  void* win_ring_fp16;             // Optional [total_slots, win_ring_len, 512] FP16
  const float* cos_sin_cache;      // [max_position, 64] FP32
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;
  int32_t win_ring_len;
  int32_t max_position;
  float norm_eps;
  int32_t direct_ring_write;       // 1: write win_ring directly (max_q_len <= 16); 0: defer to commit
} OnecatMlaRingPrepDesc;

OnecatStatus onecat_attn_mla_ring_prep_fp16(const OnecatMlaRingPrepDesc* desc,
                                            OnecatStream stream);

typedef struct OnecatMlaRingCommitDesc {
  const void* kv_normed_fp16;      // [num_tokens, 512] FP16
  void* win_ring_fp16;             // [total_slots, win_ring_len, 512] FP16
  const int32_t* query_start_loc;  // [num_seqs + 1]
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* positions;        // [num_tokens]
  int32_t num_seqs;
  int32_t window_size;
  int32_t win_ring_len;
} OnecatMlaRingCommitDesc;

OnecatStatus onecat_attn_mla_ring_commit_fp16(
    const OnecatMlaRingCommitDesc* desc, OnecatStream stream);

// ---- Per-64-Group Symmetric INT8 Paged Latent Write & Byte Block Copy ----

typedef struct OnecatPagedLatentInt8WriteDesc {
  const void* src_fp16;            // [num_tokens, dim] FP16
  void* kv_cache_i8;               // [phys_blocks, comp_bs, dim] INT8
  float* kv_scales_fp32;           // [phys_blocks, comp_bs, dim / 64] FP32
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;                   // 1 or 2
  int32_t dim;                     // 512 or 128 (multiple of 64)
  int32_t dcp_size;                // 1, 2, 4, 8
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
} OnecatPagedLatentInt8WriteDesc;

OnecatStatus onecat_attn_paged_latent_write_int8(
    const OnecatPagedLatentInt8WriteDesc* desc, OnecatStream stream);

OnecatStatus onecat_kv_block_copy_bytes(void* cache_bytes,
                                        const int32_t* src_vblocks,
                                        const int32_t* dst_vblocks,
                                        int32_t num_pairs,
                                        int32_t bytes_per_block,
                                        int32_t dcp_size, int32_t dcp_rank,
                                        int32_t virtual_dummy_block,
                                        int32_t phys_dummy_block,
                                        OnecatStream stream);

// Generic paged KV block gather (is_scatter == 0: paged -> contiguous) or
// scatter (is_scatter == 1: contiguous -> paged) for cross-node PD KV transfer.
typedef struct OnecatKvBlockTransferDesc {
  void* cache_bytes;         // [phys_blocks, bytes_per_block] paged cache buffer
  void* linear_bytes;        // [num_blocks, bytes_per_block] contiguous staging buffer
  const int32_t* phys_blocks;  // [num_blocks] local physical block IDs (< 0 skipped)
  int32_t num_blocks;
  int32_t bytes_per_block;
  int32_t is_scatter;        // 0: paged -> linear; 1: linear -> paged
} OnecatKvBlockTransferDesc;

OnecatStatus onecat_kv_block_transfer_bytes(
    const OnecatKvBlockTransferDesc* desc, OnecatStream stream);

// ---- DCP-Sharded INT8 HMMA884 MLA Indexer + Two-Stage Candidate Pruning ----

typedef struct OnecatMlaIndexInt8Desc {
  const void* q_idx_fp16;          // [num_rows, idx_heads, 128] or [dcp_size, num_rows, H/dcp, 128]
  const void* k_idx_cache_i8;      // [phys_blocks, page_size_comp, 128] INT8
  const float* k_idx_scales_fp32;  // [phys_blocks, page_size_comp, 2] FP32
  const float* q_weights_fp32;     // [num_rows, idx_heads] or [dcp_size, num_rows, H/dcp]
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_rows]
  const int32_t* positions;        // [num_rows]
  const int32_t* cand_blocks;      // Optional [num_rows, num_cand_blocks] global 8-tok block IDs
  void* out_scores_fp16;           // [num_rows, score_stride] FP16
  void* out_blk_max_fp16;          // Optional [num_rows, score_stride / 8] FP16 (ratio == 1)
  int32_t* out_owned_lb;           // Mode A: [num_seqs, max_owned_blocks] compacted logical blocks
  int32_t* out_owned_counts;       // Mode A: [num_seqs] count of owned logical blocks
  int32_t num_seqs;
  int32_t num_rows;
  int32_t idx_heads;               // 4, 8, or 32
  int32_t page_size_comp;          // block_size / ratio (8 or 16)
  int32_t max_blocks_per_seq;
  int32_t max_owned_blocks;
  int32_t ratio;                   // 1 or 2
  int32_t max_comp_len;
  int32_t score_stride;
  int32_t num_cand_blocks;         // Mode B count (e.g. 2048); 0 in Mode A
  int32_t dcp_size;                // 1, 2, 4, 8
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
  int32_t q_is_ag_layout;          // 0: [num_rows, H, 128]; 1: [dcp_size, num_rows, H/dcp, 128]
                                   // 2: INT8 queries [num_rows, 32, 128] with their scale in q_weights_fp32 and one
                                   //    scale per key row (both halves the same); Mode A, one rank, ratio 1,
                                   //    score_stride a multiple of 64
                                   // + 0x10: out_owned_lb and out_owned_counts are ready from an earlier call
} OnecatMlaIndexInt8Desc;

OnecatStatus onecat_attn_mla_index_score_int8_dcp(
    OnecatSession sess, const OnecatMlaIndexInt8Desc* desc,
    OnecatStream stream);

typedef struct OnecatMlaTopkLocalDesc {
  const void* scores_fp16;         // [num_rows, score_stride] FP16
  const int32_t* token_to_seq;     // [num_rows]
  const int32_t* positions;        // [num_rows]
  const int32_t* owned_lb;         // Mode A: [num_seqs, max_owned_blocks]
  const int32_t* owned_counts;     // Mode A: [num_seqs]
  const int32_t* cand_blocks;      // Mode B: [num_rows, num_cand_blocks] (NULL in Mode A)
  int32_t* out_topk_i32;           // Optional [num_rows, topk] global IDs (-1 padded)
  uint64_t* out_pairs_u64;         // Optional [num_rows, topk] packed (ordered_u16 << 32 | id)
  int32_t num_rows;
  int32_t score_stride;
  int32_t max_owned_blocks;
  int32_t page_size_comp;          // 8 or 16 (tokens), or 2 (8-tok blocks when elem_group_size == 8)
  int32_t ratio;                   // 1 or 2
  int32_t elem_group_size;         // 1 (tokens) or 8 (8-tok candidate blocks)
  int32_t num_cand_blocks;         // Mode B count (0 in Mode A)
  int32_t topk;                    // 512 or 2048
} OnecatMlaTopkLocalDesc;

OnecatStatus onecat_attn_mla_index_topk_local(
    const OnecatMlaTopkLocalDesc* desc, OnecatStream stream);

typedef struct OnecatMlaTopkMergeDesc {
  const uint64_t* gathered_pairs_u64;  // [dcp_size, num_rows, topk]
  int32_t* out_topk_i32;               // [num_rows, topk] global IDs (-1 padded)
  int32_t num_rows;
  int32_t dcp_size;                    // 2, 4, 8
  int32_t topk;                        // 512 or 2048
  int32_t sort_ascending;              // 1: sort valid global IDs ascending
} OnecatMlaTopkMergeDesc;

OnecatStatus onecat_attn_mla_index_topk_merge(
    const OnecatMlaTopkMergeDesc* desc, OnecatStream stream);

// ---- DCP-Sharded INT8 MLA Attention + FP32 LSE / Sink / InvRoPE Combine ----

typedef struct OnecatMlaDcpInt8AttnDesc {
  const void* q_fp16;              // [dcp_size, num_tokens, local_q_heads, 512] FP16
  const void* win_ring_fp16;       // [total_slots, win_ring_len, 512] FP16
  const void* kv_normed_fp16;      // Optional [total_step_tokens, 512] FP16 (prefill wp >= first_pos)
  const void* comp_cache_i8;       // Optional [phys_blocks, comp_bs, 512] INT8
  const float* comp_scales_fp32;   // Optional [phys_blocks, comp_bs, 8] FP32
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens] (current chunk slice)
  const int32_t* query_start_loc;  // [num_seqs + 1] (full step)
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* positions;        // [total_step_tokens] (full step; chunk begins at token_offset)
  const int32_t* topk_indices;     // Optional [num_tokens, topk] global comp indices
  void* out_local_fp16;            // [dcp_size] slots @ peer_stride_bytes: [num_tokens, local_q_heads, 512]
  float* lse_local_fp32;           // [dcp_size] slots @ peer_stride_bytes: [num_tokens, local_q_heads]
  void* workspace;                 // Split-K scratch
  size_t workspace_bytes;
  int64_t peer_stride_bytes;
  int32_t num_tokens;
  int32_t token_offset;
  int32_t local_q_heads;
  int32_t head_dim;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;                   // 0, 1, or 2
  int32_t window_size;             // 128
  int32_t win_ring_len;            // 144
  int32_t topk;                    // 512 (or 0 when ratio == 0)
  int32_t dcp_size;                // 1, 2, 4, 8
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
  float softmax_scale;
} OnecatMlaDcpInt8AttnDesc;

OnecatStatus onecat_attn_mla_dcp_int8(OnecatSession sess,
                                      const OnecatMlaDcpInt8AttnDesc* desc,
                                      OnecatStream stream);

// Direct-P2P fused DCP INT8 MLA attention: exchanges Q and O+LSE directly over
// local full-mesh NVLink inside the kernel (zero AG Q / A2A O+LSE launches or
// staging HBM traffic). `desc->q_fp16` is this rank's local Q slice;
// `desc->out_local_fp16` & `desc->lse_local_fp32` receive all peer partials.
OnecatStatus onecat_attn_mla_dcp_int8_p2p(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpInt8AttnDesc* desc, OnecatStream stream);

typedef struct OnecatMlaDcpCombineDesc {
  const void* out_partials_fp16;   // Shard 0 base (stride peer_stride_bytes across shards)
  const float* lse_partials_fp32;  // Shard 0 LSE base (stride peer_stride_bytes across shards)
  const float* attn_sink_fp32;     // [num_q_heads] FP32
  const float* cos_sin_cache;      // Optional [max_position, 64] FP32
  const int32_t* positions;        // [num_tokens] (current chunk slice)
  void* out_fp16;                  // [num_tokens, H, 512] or [2, out_group_stride_tokens, 8, 512]
  int64_t peer_stride_bytes;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;
  int32_t num_shards;
  int32_t max_position;
  int32_t group2_layout;
  int32_t out_group_stride_tokens;
  int32_t out_token_offset;
} OnecatMlaDcpCombineDesc;

OnecatStatus onecat_attn_mla_dcp_combine_invrope(
    const OnecatMlaDcpCombineDesc* desc, OnecatStream stream);

OnecatStatus onecat_attn_mla_dcp_int8_fused(
    OnecatSession sess, const OnecatMlaDcpInt8AttnDesc* attn_desc,
    const OnecatMlaDcpCombineDesc* combine_desc, OnecatStream stream);

// ---- DCP-Sharded Token-Sparse MQA/GQA Paged Attention + Exact FP32 LSE ----

typedef struct OnecatDcpTokenSparseMqaDesc {
  const void* q;                   // [num_tokens, num_q_heads, head_dim] FP16
                                   // or [dcp_size, num_tokens, num_q_heads, head_dim] if q_is_ag_layout != 0
  const void* k_cache;             // [phys_blocks, block_size, num_kv_heads, head_dim] (FP16/FP8/INT8)
  const void* v_cache;             // [phys_blocks, block_size, num_kv_heads, head_dim] (FP16/FP8/INT8)
  const float* k_scales;           // Optional [phys_blocks, block_size, num_kv_heads] FP32 (FP8/INT8 KV)
  const float* v_scales;           // Optional [phys_blocks, block_size, num_kv_heads] FP32 (FP8/INT8 KV)
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* topk_tokens;      // [num_tokens, topk_stride] selected logical token positions (-1 padded)
  const int32_t* token_to_seq;     // Optional [num_tokens] (NULL -> tok / max_q_len if max_q_len > 0 else tok)
  const int32_t* seq_lens;         // [num_seqs] total KV length per sequence
  const int32_t* query_positions;  // Optional [num_tokens] causal max position per query (NULL -> seq_lens only)
  void* out_local;                 // [num_tokens, num_q_heads, head_dim] FP16 (or [dcp_size] slots @ peer_stride_bytes)
  float* lse_local;                // [num_tokens, num_q_heads] FP32 (optional if dcp_size == 1; -INF when 0 keys)
  void* workspace;                 // Optional Split-K FP32 scratch
  size_t workspace_bytes;
  int64_t peer_stride_bytes;       // 0 = contiguous; >0 = byte stride per sub-rank slot when q_is_ag_layout != 0
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t max_q_len;               // Used when token_to_seq == NULL
  int32_t top_k;                   // Selected logical token indices per query (e.g. 64..2048)
  int32_t topk_stride;             // Row stride in topk_tokens (<= 0 defaults to top_k)
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;             // Q heads per rank group (e.g. 4 on TP4, 16 on TP1)
  int32_t num_kv_heads;            // KV heads (e.g. 1 for MQA-1; general GQA num_q_heads % num_kv_heads == 0)
  int32_t head_dim;                // 256
  int32_t block_size;              // Paged KV block size (typically 16)
  int32_t dcp_size;                // Power of 2 (1, 2, 4, ...)
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;     // Reserved CUDA-Graph virtual dummy block (<= 0 disables)
  int32_t phys_dummy_block;        // Local physical dummy block mapped from virtual_dummy_block
  int32_t q_is_ag_layout;          // 0: flat [M, Hq, D]; 1: AllGathered [dcp_size, M, Hq, D] + strided peer outputs
  float softmax_scale;
  OnecatKvCodec kv_codec;          // ONECAT_KV_FP16, ONECAT_KV_FP8_E4M3, or ONECAT_KV_INT8_PER_TOKEN_HEAD
} OnecatDcpTokenSparseMqaDesc;

OnecatStatus onecat_attn_dcp_token_sparse_mqa(
    const OnecatDcpTokenSparseMqaDesc* desc, OnecatStream stream);

// ---- LayerNorm, DSA Indexer Prep & DCP MQA/GQA Paged KV Write ----

typedef struct OnecatLayerNormDesc {
  const void* input;   // [num_tokens, hidden_size] FP16
  const void* weight;  // [hidden_size] FP16
  const void* bias;    // Optional [hidden_size] FP16 (NULL = zero bias)
  void* output;        // [num_tokens, hidden_size] FP16 (may alias input)
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;           // e.g. 1e-6f
} OnecatLayerNormDesc;

OnecatStatus onecat_layernorm_fp16(const OnecatLayerNormDesc* desc,
                                   OnecatStream stream);

typedef struct OnecatDsaIndexerPrepDesc {
  const void* k_raw_fp16;          // [num_tokens, 128] FP16
  const void* k_norm_weight_fp16;  // [128] FP16 (LayerNorm weight)
  const void* k_norm_bias_fp16;    // Optional [128] FP16 (LayerNorm bias)
  const void* weights_raw_fp16;    // Optional [num_tokens, idx_heads] FP16
  void* k_cache_i8;                // [phys_blocks, page_size, 128] INT8 (matches mla_indexer_v4)
  float* k_scales_fp32;            // [phys_blocks, page_size, 2] FP32 (per-64-group symmetric INT8 scale)
  float* q_weights_out_fp32;       // Optional [num_tokens, idx_heads] FP32 (scaled by weights_scale)
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t idx_heads;               // e.g. 4, 8, or 32
  int32_t max_blocks_per_seq;
  int32_t block_size;              // Paged KV block size (e.g. 16 or 64)
  int32_t dcp_size;                // Power of 2 (1, 2, 4, 8)
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;     // Reserved CUDA-Graph virtual dummy block (<= 0 disables)
  int32_t phys_dummy_block;        // Local physical dummy block mapped from virtual_dummy_block
  float norm_eps;                  // e.g. 1e-6f
  float weights_scale;             // e.g. (head_dim * idx_heads)^(-0.5)
} OnecatDsaIndexerPrepDesc;

OnecatStatus onecat_dsa_indexer_prep_int8(const OnecatDsaIndexerPrepDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatDcpMqaKvWriteDesc {
  const void* k_src_fp16;          // [num_tokens, num_kv_heads * head_dim] FP16 (strided via k_row_stride)
  const void* v_src_fp16;          // [num_tokens, num_kv_heads * head_dim] FP16 (strided via v_row_stride)
  void* k_cache;                   // [phys_blocks, block_size, num_kv_heads, head_dim] (FP16/FP8/INT8; matches dcp_token_sparse_mqa)
  void* v_cache;                   // Same layout as k_cache (matches dcp_token_sparse_mqa)
  float* k_scales;                 // FP8/INT8: [phys_blocks, block_size, num_kv_heads] FP32 (matches dcp_token_sparse_mqa); FP16: NULL
  float* v_scales;                 // Same layout as k_scales
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t k_row_stride;            // Elements per token in k_src_fp16 (<= 0 => num_kv_heads * head_dim)
  int32_t v_row_stride;            // Elements per token in v_src_fp16 (<= 0 => num_kv_heads * head_dim)
  int32_t num_kv_heads;            // KV heads (e.g. 1 for MQA-1)
  int32_t head_dim;                // Head dimension (e.g. 256)
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t dcp_size;
  int32_t dcp_rank;
  int32_t virtual_dummy_block;     // Reserved CUDA-Graph virtual dummy block (<= 0 disables)
  int32_t phys_dummy_block;
  int32_t kv_codec;                // OnecatKvCodec: ONECAT_KV_FP16, ONECAT_KV_FP8_E4M3, ONECAT_KV_INT8_PER_TOKEN_HEAD
  float fp8_amax_floor;            // e.g. 0.0f or 1e-10f
} OnecatDcpMqaKvWriteDesc;

OnecatStatus onecat_dcp_mqa_kv_write(const OnecatDcpMqaKvWriteDesc* desc,
                                     OnecatStream stream);

// ---- Sparse MLA in the latent space: queries folded into the 512 latent values that all heads share ----
// A context row is 576 INT8 values: 512 normed latent ones (key and value in one) and the 64 of the rotary key,
// with one scale for each of the two parts. Rows live in a paged bank, or in a ring per state slot.

typedef struct OnecatRopeAnglesDesc {
  const int32_t* positions;   // [num_tokens, num_axes]
  const int32_t* pair_axis;   // Optional [num_pairs]: the axis of every pair (NULL: axis 0)
  const float* inv_freq_fp32; // [num_pairs]
  float* out_cos_sin_fp32;    // [num_tokens, num_pairs, 2]
  // Optional, all three: shift_by_slot[state_slots[token_to_seq[t]]] is added to the positions of token t. Behind a
  // picture a text goes on at another angle than its place in the context says.
  const int32_t* token_to_seq;
  const int32_t* state_slots;
  const int32_t* shift_by_slot;
  int32_t num_tokens;
  int32_t num_axes;           // 1, or 3 for time, height and width
  int32_t num_pairs;
} OnecatRopeAnglesDesc;

OnecatStatus onecat_rope_angles_fp32(const OnecatRopeAnglesDesc* desc, OnecatStream stream);

// One matrix per head: out[t, h] = W[h] in[t, h], and the last 64 values rotated instead of multiplied.
typedef struct OnecatHeadLinearDesc {
  const void* input_fp16;        // [num_tokens, num_heads, in_dim + rotary_dim] FP16
  const void* weight_packed;     // of onecat_head_linear_pack_int8
  const float* rope_cos_sin_fp32; // [num_tokens, 32, 2] if rotary_dim is 64
  void* output_fp16;             // [num_tokens, num_heads, out_dim + rotary_dim] FP16
  int32_t num_tokens;
  int32_t num_heads;
  int32_t in_dim;                // multiple of 32, up to 512
  int32_t out_dim;               // multiple of 128 (SM80) or 256 (SM70)
  int32_t rotary_dim;            // 0 or 64
} OnecatHeadLinearDesc;

OnecatStatus onecat_head_linear_int8(const OnecatHeadLinearDesc* desc, OnecatStream stream);

typedef struct OnecatHeadLinearPackDesc {
  const float* src_fp32;     // W[h][o][i] is factor times what is at h * head_stride + o * out_stride + i * in_stride
  void* weight_packed;       // [num_heads, out_dim, in_dim] INT8 in the order of the card, then [num_heads, out_dim] FP32
  int64_t head_stride;
  int64_t out_stride;
  int64_t in_stride;
  int32_t num_heads;
  int32_t in_dim;
  int32_t out_dim;
  float factor;
} OnecatHeadLinearPackDesc;

OnecatStatus onecat_head_linear_pack_int8(const OnecatHeadLinearPackDesc* desc, OnecatStream stream);

// Context rows in 4 bits. A bank holds all rows of a layer under one count: the pages of the context from row 0 on
// (block * block_size + place in the block), and behind them what else the caller has room for.
//   latent_u4   [rows, 256]: 512 latent values after the transform above, (u - 7.5) * scale with u = 0..15. 32-bit
//               word c has the values 8c .. 8c + 7: byte j has 8c + j in its low half and 8c + 4 + j in its high one.
//   rotary_u8   [rows, 64]: rotary key after its rotation, (u - 128) * scale with u = 1..255.
//   scales_fp32 [rows, 2]: {latent scale, rotary scale / latent scale}. A latent scale of zero marks an empty row.
// A row in 8 bits is a pair: a coarse row with 16 times the scale of a fine one, which has a rotary scale of zero.
//
// Pages may be more than the card has room for: those of the first blocks lie on the card, all others in CPU RAM
// (onecat_vram_alloc_mapped), further back in the same bank. The programs use copies of these rows on the card, either
//   a mirror, all rows in RAM in the same order, which the caller brings before the lists are read, or
//   a cache of 8 * cache_sets places, which the programs manage. Banks with the same picks are a group, and groups may
//   share the places if they take turns.
// Rows without a copy are read over PCIe.
typedef struct OnecatMlaSparseTiers {
  int32_t card_rows;       // a row of the pages from here on is row - card_rows + ram_first of the bank
  int32_t ram_first;
  int32_t ram_rows;
  int32_t mirror_first;    // row of the first copy (0: no mirror)
  int32_t cache_first;     // row of the first place
  int32_t cache_sets;      // a power of two, 2 or more
  int32_t cache_group;     // number of the group
  int32_t reserved;
  // [cache_sets, 8] UINT64, zero at first (NULL: no cache). A caller who changes rows in RAM or in the places by other
  // means than the row write clears it again.
  void* cache_places;
  int32_t* cache_missed;   // [8 * cache_sets, 2]
  int32_t* cache_state;    // [4], zero at first
} OnecatMlaSparseTiers;

typedef struct OnecatMlaSparseRowWriteDesc {
  const void* kv_raw_fp16;        // [num_tokens, 576] FP16: latent values before the norm, rotary key not rotated
  const void* latent_norm_fp16;   // [512] FP16, weight of the RMS norm
  const float* rope_cos_sin_fp32; // [num_tokens, 32, 2]
  void* latent_u4;                // the bank
  void* rotary_u8;
  float* scales_fp32;
  const int32_t* block_table;     // [num_seqs, max_blocks_per_seq] physical blocks (NULL: write pairs to the rings)
  const int32_t* state_slots;     // [num_seqs], < 0: no slot
  const int32_t* token_to_seq;    // [num_tokens], < 0 skips the token
  const int32_t* positions;       // [num_tokens], < 0 skips the token
  int32_t num_tokens;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  // With pages: a slot has slot_rows + slot_ring fine rows from slot_base + slot * (slot_rows + slot_ring) on. The first
  // ones stay with the positions below slot_rows, the others are a ring for all later ones (row position % slot_ring).
  // A row with a fine half is written in 8 bits, and its coarse half alone is good in 4 bits once the fine one is gone.
  // Without: ring of slot_rows pairs, the coarse row is slot_base + 2 * (slot * slot_rows + position % slot_rows).
  int32_t slot_base;
  int32_t slot_rows;
  float norm_eps;
  int32_t opens_group;                // with a cache: the first bank of its group, before the lists of the step
  int32_t slot_ring;                  // 0: later positions are kept in 4 bits only
  const OnecatMlaSparseTiers* tiers;  // read by the CPU (NULL: all pages are on the card)
} OnecatMlaSparseRowWriteDesc;

OnecatStatus onecat_attn_mla_sparse_row_write_int4(const OnecatMlaSparseRowWriteDesc* desc, OnecatStream stream);

// Copies runs of rows inside a bank, for example to keep the rows of a slot for a later request.
typedef struct OnecatMlaSparseRowCopyDesc {
  void* latent_u4;  // the bank
  void* rotary_u8;
  float* scales_fp32;
  const int32_t* runs;  // [num_runs, 3]: first source row, first target row, rows. No target is a source.
  int32_t num_runs;
  int32_t max_rows;  // of a run
} OnecatMlaSparseRowCopyDesc;

OnecatStatus onecat_attn_mla_sparse_row_copy_int4(const OnecatMlaSparseRowCopyDesc* desc, OnecatStream stream);

// From positions to the rows that a token reads, for all layers with the same picks. A list has
//   entries   0 .. 255 (only if ring_len > 0): the pairs of the last up to 128 rows of the token's ring, right before
//                      entry 256, the token's own last;
//   behind them: the pairs of the picks below fine_rows and of those among the last fine_last positions up to the
//                      token, then the other picks, both in the order of the picks.
typedef struct OnecatMlaSparseRowListDesc {
  const int32_t* topk_tokens;   // [num_tokens, topk_stride] positions; < 0 or after the token: no row
  const int32_t* block_table;   // [num_seqs, max_blocks_per_seq] physical blocks
  const int32_t* state_slots;   // [num_seqs], < 0: neither fine rows nor a ring
  const int32_t* token_to_seq;  // [num_tokens], < 0: an empty list
  const int32_t* positions;     // [num_tokens]
  int32_t* row_lists;           // [num_tokens, list_stride]
  int32_t* row_counts;          // [num_tokens, 4]: ring entries, entries in pairs behind them, all behind them, 0
  int32_t num_tokens;
  int32_t top_k;                // up to 2048
  int32_t topk_stride;          // 0: top_k; < 0: all tokens share the first list
  int32_t list_stride;          // at least the ring's 256 + top_k + min(top_k, fine_rows + fine_last)
  int32_t max_blocks_per_seq;
  int32_t block_size;           // a power of two
  int32_t fine_base;            // like slot_base, slot_rows and slot_ring of the writes to pages
  int32_t fine_rows;
  int32_t fine_ring;
  int32_t fine_last;            // up to fine_ring less the positions behind a token that are written before it reads
  int32_t ring_base;            // like slot_base and slot_rows of the writes to rings
  int32_t ring_len;             // 0: no ring
  const OnecatMlaSparseTiers* tiers;  // read by the CPU (NULL: all pages are on the card)
} OnecatMlaSparseRowListDesc;

OnecatStatus onecat_attn_mla_sparse_row_list(const OnecatMlaSparseRowListDesc* desc, OnecatStream stream);

typedef struct OnecatMlaSparseRowBank {
  void* latent_u4;
  void* rotary_u8;
  float* scales_fp32;
} OnecatMlaSparseRowBank;

// Copies the rows that the last lists did not find in the cache from CPU RAM to their places, in all banks of the group.
// Has to follow every launch of the lists with a cache.
typedef struct OnecatMlaSparseRowFetchDesc {
  const OnecatMlaSparseRowBank* banks;  // [num_banks], read by the CPU
  const OnecatMlaSparseTiers* tiers;    // read by the CPU
  int32_t num_banks;                    // up to 8
  int32_t reserved;
} OnecatMlaSparseRowFetchDesc;

OnecatStatus onecat_attn_mla_sparse_row_fetch_int4(const OnecatMlaSparseRowFetchDesc* desc, OnecatStream stream);

// An array with a record per block of context. Records from block jump_from on lie jump_bytes further, as those of a
// bank in CPU RAM do.
typedef struct OnecatKvBlockArray {
  void* base;
  int64_t jump_bytes;
  int32_t bytes_per_block;  // a multiple of 16
  int32_t jump_from;
} OnecatKvBlockArray;

// Copies blocks in many arrays with one launch, for example the rows and the index keys of all layers.
typedef struct OnecatKvBlockCopyManyDesc {
  const OnecatKvBlockArray* arrays;   // [num_arrays], read by the card
  const int32_t* src_blocks;          // [num_pairs], read by the card
  const int32_t* dst_blocks;          // no target is a source
  const OnecatMlaSparseTiers* tiers;  // read by the CPU: with a cache, the rows of the targets lose their places
  int32_t num_arrays;
  int32_t num_pairs;
  int32_t block_size;  // rows per block and groups of banks that share the cache, for `tiers` (its cache_group is 0)
  int32_t num_groups;
} OnecatKvBlockCopyManyDesc;

OnecatStatus onecat_kv_block_copy_many(const OnecatKvBlockCopyManyDesc* desc, OnecatStream stream);

// Index search inputs with rotary positions on the first 64 of 128 dims: LayerNorm, rotation and INT8 write of the
// keys, rotation and INT8 copy of the queries, weights of the heads times the scales of their queries. Every row has
// one scale for its 128 values. Feeds onecat_attn_mla_index_score_int8_dcp with q_is_ag_layout = 2.
typedef struct OnecatRotaryIndexPrepDesc {
  const void* k_raw_fp16;          // [num_tokens, 128] FP16
  const float* k_norm_weight_fp32; // [128]
  const float* k_norm_bias_fp32;   // [128]
  const void* weights_raw_fp16;    // [num_tokens, idx_heads] FP16
  const float* rope_cos_sin_fp32;  // [num_tokens, 32, 2]
  const void* q_raw_fp16;          // [num_tokens, idx_heads, 128] FP16
  void* q_out_i8;                  // [num_tokens, idx_heads, 128] INT8, not on top of q_raw_fp16
  void* k_cache_i8;                // [phys_blocks, block_size, 128] INT8
  float* k_scales_fp32;            // [phys_blocks, block_size, 2] FP32, both the same
  float* q_weights_out_fp32;       // [num_tokens, idx_heads] FP32: weight * weights_scale * scale of the query
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] physical blocks
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t idx_heads;               // up to 32
  int32_t max_blocks_per_seq;
  int32_t block_size;
  float norm_eps;
  float weights_scale;
} OnecatRotaryIndexPrepDesc;

OnecatStatus onecat_attn_rotary_index_prep_int8(const OnecatRotaryIndexPrepDesc* desc, OnecatStream stream);

typedef struct OnecatMlaSparseInt4Desc {
  const void* q_fp16;          // [num_tokens, num_heads, 576] FP16: latent query after the transform, rotary query
  const void* latent_u4;       // the bank
  const void* rotary_u8;
  const float* scales_fp32;
  const int32_t* row_lists;    // [num_tokens, list_stride]
  const int32_t* row_counts;   // [num_tokens, 4]
  void* out_fp16;              // [num_tokens, num_heads, 512] FP16, in the transformed latent space
  void* workspace;             // onecat_attn_mla_sparse_int4_workspace_bytes; without it one block serves a token
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_heads;           // up to onecat_attn_mla_sparse_int4_max_heads
  int32_t list_stride;
  int32_t ring_entries;        // 256 if the lists were made with a ring, otherwise 0
  int32_t with_ring;           // 0: read only what is behind the ring's entries
  float softmax_scale;
  float typical_scale;         // the usual latent scale of a row, within a factor of about 10
} OnecatMlaSparseInt4Desc;

int32_t onecat_attn_mla_sparse_int4_max_heads(void);

OnecatStatus onecat_attn_mla_sparse_int4_workspace_bytes(int32_t num_tokens, int32_t num_heads, int32_t list_stride,
                                                         size_t* out_bytes);

OnecatStatus onecat_attn_mla_sparse_int4(const OnecatMlaSparseInt4Desc* desc, OnecatStream stream);

// h = base + sigmoid(weight . rms_norm(base) + bias) * (h - base), one gate per token.
typedef struct OnecatResidualGateDesc {
  const void* base_fp16;    // [num_tokens, hidden_size] FP16
  const float* weight_fp32; // [hidden_size]
  const float* bias_fp32;   // Optional [1]
  void* h_inout_fp16;       // [num_tokens, hidden_size] FP16
  int32_t num_tokens;
  int32_t hidden_size;      // multiple of 8
  float norm_eps;
} OnecatResidualGateDesc;

OnecatStatus onecat_residual_gate_fp16(const OnecatResidualGateDesc* desc, OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_OPS_ATTENTION_MLA_H
