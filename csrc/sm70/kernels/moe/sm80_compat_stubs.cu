// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — SM70 stubs for Ampere SM80-only native TensorCore ops
// (preserves 1:1 C ABI symbol parity between lib1cat_sm70.so and lib1cat_sm80.so).
#include "onecat/ops_attention_mla.h"
#include "onecat/ops_fp8_tiles.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_spec_decode.h"
#include "runtime/internal.hpp"

extern "C" {

OnecatStatus onecat_moe_fitq_relu2_workspace_bytes(
    int32_t /*max_tokens*/, int32_t /*hidden_size*/, int32_t /*max_inter*/,
    int32_t /*top_k*/, int32_t /*num_experts*/, size_t* out_bytes) {
  if (out_bytes) *out_bytes = 0;
  onecat::detail::set_last_error(
      "onecat_moe_fitq_relu2_workspace_bytes requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_moe_fitq_relu2_forward(
    OnecatSession /*sess*/, const OnecatMoeFitqRelu2Desc* /*desc*/,
    OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_moe_fitq_relu2_forward requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_gemm_sm8_multi(OnecatSession /*sess*/,
                                   const OnecatGemmSm8MultiDesc* /*desc*/,
                                   OnecatStream /*stream*/) {
  onecat::detail::set_last_error("onecat_gemm_sm8_multi requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_gemm_fp8_tiles_from_rows(const void* /*codes*/, void* /*tiles*/, int32_t /*n*/,
                                             int32_t /*k*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error("onecat_gemm_fp8_tiles_from_rows requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_gemm_fp8_tiles_int8_bytes(int32_t /*n*/, int32_t /*k*/, int32_t /*m*/,
                                              int32_t /*input_columns*/,
                                              size_t* /*weight_bytes*/, size_t* /*code_bytes*/) {
  onecat::detail::set_last_error("onecat_gemm_fp8_tiles_int8 requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_gemm_fp8_tiles_int8(const OnecatGemmFp8TilesInt8Desc* /*desc*/,
                                        OnecatStream /*stream*/) {
  onecat::detail::set_last_error("onecat_gemm_fp8_tiles_int8 requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_lm_head_sm8_scan_pack(
    const void* const* /*weight*/, const void* const* /*scales*/,
    int32_t /*num_planes*/, void* /*out_weight*/, void* /*out_scales*/,
    int32_t /*n*/, int32_t /*k*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_lm_head_sm8_scan_pack requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_lm_head_sm8_topk_workspace_bytes(int32_t /*max_m*/,
                                                     int32_t /*n*/, int32_t /*k*/,
                                                     size_t* /*out_bytes*/) {
  onecat::detail::set_last_error("onecat_lm_head_sm8_topk requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_lm_head_sm8_topk(const OnecatLmHeadSm8TopkDesc* /*desc*/,
                                     OnecatStream /*stream*/) {
  onecat::detail::set_last_error("onecat_lm_head_sm8_topk requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_lm_head_scan_copy_rows(const OnecatLmHeadScanCopyDesc* /*desc*/,
                                          OnecatStream /*stream*/) {
  onecat::detail::set_last_error("onecat_lm_head_scan_copy_rows requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_lm_head_scan_topk(const OnecatLmHeadScanTopkDesc* /*desc*/,
                                          OnecatStream /*stream*/) {
  onecat::detail::set_last_error("onecat_lm_head_scan_topk requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_spec_sample_draft(const OnecatSpecSampleDraftDesc* /*desc*/,
                                          OnecatStream /*stream*/) {
  onecat::detail::set_last_error("onecat_spec_sample_draft requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_spec_sample_verify(const OnecatSpecSampleVerifyDesc* /*desc*/,
                                          OnecatStream /*stream*/) {
  onecat::detail::set_last_error("onecat_spec_sample_verify requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_moe_mxfp4_marlin_gemm(
    OnecatSession /*sess*/, const OnecatMoeMxfp4MarlinDesc* /*desc*/,
    OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_moe_mxfp4_marlin_gemm requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_moe_mxfp4_marlin_ksum(const float* /*partials_fp32*/,
                                          void* /*out_bf16*/,
                                          int32_t /*k_split*/,
                                          int32_t /*num_slots*/, int32_t /*n*/,
                                          OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_moe_mxfp4_marlin_ksum requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_gemm_sm8_lm_head(OnecatSession /*sess*/,
                                     const OnecatGemmSm8LmHeadDesc* /*desc*/,
                                     OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_gemm_sm8_lm_head requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_gemm_sm8_pack_weights(
    const uint8_t* /*q_sm8*/, const void* /*scales_bf16*/,
    void* /*out_weight_packed*/, void* /*out_scales_packed*/, int32_t /*n*/,
    int32_t /*k*/, int32_t /*num_groups*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_gemm_sm8_pack_weights requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_gemm_sm8_quant_pack_fp16(
    const void* /*weight_fp16*/, void* /*out_weight_packed*/,
    void* /*out_scales_packed*/, int32_t /*n*/, int32_t /*k*/,
    int32_t /*group_size*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_gemm_sm8_quant_pack_fp16 requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_gemm_bf16_gemv(OnecatSession /*sess*/,
                                   const OnecatGemmBf16GemvDesc* /*desc*/,
                                   OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_gemm_bf16_gemv requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_gemm_fp8_grouped_sm70(OnecatSession sess,
                                          const OnecatGemmFp8Desc* desc,
                                          int32_t num_groups,
                                          OnecatStream stream) {
  if (num_groups == 2) {
    return onecat_gemm_fp8_grouped2_sm70(sess, desc, stream);
  }
  onecat::detail::set_last_error(
      "onecat_gemm_fp8_grouped_sm70(num_groups!=2) requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_local_gumbel_argmax_fp16(
    const void* /*logits*/, const float* /*temperatures*/,
    const uint64_t* /*seeds*/, const int32_t* /*positions*/, int32_t /*rows_per_seq*/,
    float* /*out_max_vals*/, int32_t* /*out_max_ids*/, int32_t /*batch_size*/,
    int32_t /*local_vocab_size*/, int32_t /*vocab_offset*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_local_gumbel_argmax_fp16 requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_local_gumbel_topk_fp16(
    const void* /*logits*/, const float* /*temperatures*/,
    const uint64_t* /*seeds*/, const int32_t* /*positions*/, int32_t /*rows_per_seq*/,
    int32_t* /*out_packed*/, int32_t /*batch_size*/, int32_t /*local_vocab_size*/,
    int32_t /*vocab_offset*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_local_gumbel_topk_fp16 requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_nucleus_mass_fp16(
    const void* /*logits*/, const int32_t* /*gathered*/, const float* /*temperatures*/,
    int32_t /*rows_per_seq*/, int32_t* /*out_words*/, float* /*out_mass*/,
    int32_t /*world_size*/, int32_t /*batch_size*/, int32_t /*local_vocab_size*/,
    OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_nucleus_mass_fp16 requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_nucleus_pick(const int32_t* /*words*/, const float* /*mass*/,
                                 const float* /*top_ps*/, int32_t /*rows_per_seq*/,
                                 int32_t* /*out_token_ids*/, int32_t /*world_size*/,
                                 int32_t /*batch_size*/, OnecatStream /*stream*/) {
  onecat::detail::set_last_error("onecat_nucleus_pick requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_attn_mla_dcp_int8_fused(
    OnecatSession sess, const OnecatMlaDcpInt8AttnDesc* attn_desc,
    const OnecatMlaDcpCombineDesc* combine_desc, OnecatStream stream) {
  OnecatStatus st = onecat_attn_mla_dcp_int8(sess, attn_desc, stream);
  if (st != ONECAT_OK) return st;
  return onecat_attn_mla_dcp_combine_invrope(combine_desc, stream);
}

}  // extern "C"
