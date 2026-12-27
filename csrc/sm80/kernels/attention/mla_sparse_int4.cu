// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L2 Attention: C entry points of the sparse MLA over 4-bit rows and the operators around it.
// STRICT HYGIENE: Zero Torch / Python / getenv, no allocation or host sync.

#include <algorithm>
#include <cmath>

#include "mla_sparse_once.cuh"
#include "mla_sparse_prep.cuh"

namespace {

using namespace onecat::mla_sparse;
using onecat::sm70::check_kernel_launch;

constexpr int kMaxSplits = 20;

int32_t ceil_div(int32_t a, int32_t b) { return (a + b - 1) / b; }

// As many splits per token as let every block have its own SM, but no more than its longest split needs.
int32_t splits_for(int32_t tokens, int32_t entries) {
  const int32_t steps = std::max(1, ceil_div(entries, kStep));
  const int32_t room = std::clamp(kSms / std::max(1, tokens), 1, kMaxSplits);
  return ceil_div(steps, ceil_div(steps, room));
}

// Warps of a block that takes 16 entries per warp at once, if that lets every block have its own SM. Else 0.
int32_t warps_at_once(int32_t tokens, int32_t entries) {
  for (const int32_t warps : {8, 10, 12, 14, 16}) {
    const int32_t splits = ceil_div(entries, 16 * warps);
    if (splits <= kMaxSplits && static_cast<int64_t>(splits) * tokens <= kSms) return entries % 16 == 0 ? warps : 0;
  }
  return 0;
}

size_t lse_bytes(int64_t splits, int32_t tokens, int32_t heads) {
  return (static_cast<size_t>(splits * tokens * heads) * sizeof(float) + 15u) & ~size_t{15};
}

size_t workspace_bytes(int64_t splits, int32_t tokens, int32_t heads) {
  if (splits <= 1) return 0;
  return lse_bytes(splits, tokens, heads) + static_cast<size_t>(splits * tokens * heads) * kLatent * sizeof(uint16_t);
}

bool aligned16(std::initializer_list<const void*> all) {
  uintptr_t bits = 0;
  for (const void* p : all) bits |= reinterpret_cast<uintptr_t>(p);
  return (bits & 15u) == 0u;
}

OnecatStatus invalid(const char* what) {
  onecat::detail::set_last_error(what);
  return ONECAT_ERR_INVALID_ARG;
}

// Enters the device of the stream, checks it and runs `launch(stream)`.
template <class Launch>
OnecatStatus on_stream(OnecatStream stream, const char* name, Launch&& launch) {
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice guard(dev);
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, name);
  launch(onecat::detail::unwrap_stream(stream), dev);
  return check_kernel_launch(name);
}

// Shared memory limits, once per device.
template <class Kernel>
cudaError_t allow_smem(std::atomic<uint32_t>& done, int dev, Kernel kernel, int bytes, int percent) {
  const uint32_t bit = (dev >= 0 && dev < 32) ? 1u << dev : 0u;
  if (bit != 0u && (done.load(std::memory_order_relaxed) & bit) != 0u) return cudaSuccess;
  cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err == cudaSuccess) err = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, percent);
  if (err == cudaSuccess) done.fetch_or(bit, std::memory_order_relaxed);
  return err;
}

// The scales of the outputs, behind the numbers of all heads.
float* head_scales(const void* packed, int64_t numbers) {
  return reinterpret_cast<float*>(static_cast<char*>(const_cast<void*>(packed)) + numbers);
}

template <int kGroups, int kWarps, int kAhead>
OnecatStatus launch_head_linear(const HeadLinearParams& p, cudaStream_t stream, int dev) {
  constexpr auto kernel = head_linear_kernel<kGroups, kWarps, kAhead>;
  static std::atomic<uint32_t> done{0u};
  ONECAT_CUDA_CHECK(allow_smem(done, dev, kernel, kGroups * kMaxIn * 16, 50));
  const dim3 grid(static_cast<unsigned>(p.heads * (p.out_dim / (kWarps * kTileOut))),
                  static_cast<unsigned>(ceil_div(p.tokens, 8 * kGroups)));
  kernel<<<grid, 32 * kWarps, static_cast<size_t>(kGroups) * p.in_dim * 16, stream>>>(p);
  return ONECAT_OK;
}

bool is_bank(const void* latent, const void* rotary, const void* scales) {
  return latent != nullptr && rotary != nullptr && scales != nullptr && aligned16({latent, rotary, scales});
}

RowBank bank_of(const void* latent, const void* rotary, const float* scales) {
  return {static_cast<uint4*>(const_cast<void*>(latent)), static_cast<uint4*>(const_cast<void*>(rotary)),
          reinterpret_cast<float2*>(const_cast<float*>(scales))};
}

// All rows are on the card without a description. False if it makes no sense.
bool tiers_of(const OnecatMlaSparseTiers* d, RowTiers* out) {
  *out = RowTiers{};
  out->card_rows = INT32_MAX;
  if (d == nullptr) return true;
  if (d->card_rows < 0 || d->ram_first < d->card_rows || d->mirror_first < 0) return false;
  out->card_rows = d->card_rows;
  out->to_ram = d->ram_first - d->card_rows;
  if (d->mirror_first > 0) {
    out->to_mirror = d->mirror_first - d->ram_first;
    return out->to_mirror != 0;
  }
  if (d->cache_places == nullptr) return true;
  const int64_t tags = (static_cast<int64_t>(d->cache_group) + 1) * d->ram_rows;
  if (d->cache_missed == nullptr || d->cache_state == nullptr || d->cache_sets < 2 ||
      (d->cache_sets & (d->cache_sets - 1)) != 0 || d->cache_first < 0 || d->cache_group < 0 || d->ram_rows <= 0 ||
      tags >= UINT32_MAX) {
    return false;
  }
  out->places = static_cast<Place*>(d->cache_places);
  out->missed = reinterpret_cast<int2*>(d->cache_missed);
  out->state = reinterpret_cast<uint32_t*>(d->cache_state);
  out->set_shift = 32 - __builtin_ctz(static_cast<unsigned>(d->cache_sets));
  out->first = d->cache_first;
  // Tags start at 1: a place that nobody took yet is 0.
  out->to_tag = static_cast<uint32_t>(d->cache_group) * static_cast<uint32_t>(d->ram_rows) + 1u -
                static_cast<uint32_t>(d->ram_first);
  return true;
}

// One launch for the attention, then one that joins the splits if there are any.
template <class Kernel>
OnecatStatus launch_attention(std::atomic<uint32_t>& done, Kernel kernel, const AttentionParams& p, int32_t tokens,
                              int threads, size_t bytes, OnecatStream stream) {
  constexpr const char* kName = "onecat_attn_mla_sparse_int4";
  cudaError_t err = cudaSuccess;
  const OnecatStatus launched = on_stream(stream, kName, [&](cudaStream_t s, int dev) {
    err = allow_smem(done, dev, kernel, static_cast<int>(bytes), kCarveout);
    if (err != cudaSuccess) return;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(p.splits));
    kernel<<<grid, static_cast<unsigned>(threads), bytes, s>>>(p);
    if (p.splits > 1) mla_sparse_join_kernel<<<static_cast<unsigned>(tokens * p.heads), kLatent / 8, 0, s>>>(p);
  });
  return err != cudaSuccess ? onecat::detail::check_cuda(err, kName) : launched;
}

template <bool kSplits>
OnecatStatus launch_in_steps(const AttentionParams& p, int32_t tokens, OnecatStream stream) {
  static std::atomic<uint32_t> done{0u};
  return launch_attention(done, mla_sparse_int4_kernel<kSplits>, p, tokens, kThreads, sizeof(Smem), stream);
}

template <int kWide>
OnecatStatus launch_at_once(const AttentionParams& p, int32_t tokens, OnecatStream stream) {
  static std::atomic<uint32_t> done{0u};
  return launch_attention(done, mla_sparse_int4_once_kernel<kWide>, p, tokens, 32 * kWide, sizeof(SmemOnce<kWide>),
                          stream);
}

}  // namespace

extern "C" {

OnecatStatus onecat_rope_angles_fp32(const OnecatRopeAnglesDesc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_rope_angles_fp32: null descriptor");
  if (d->num_tokens <= 0) return ONECAT_OK;
  if (d->positions == nullptr || d->inv_freq_fp32 == nullptr || d->out_cos_sin_fp32 == nullptr || d->num_axes < 1 ||
      d->num_pairs < 1 || (reinterpret_cast<uintptr_t>(d->out_cos_sin_fp32) & 7u) != 0u ||
      static_cast<int64_t>(d->num_tokens) * d->num_pairs > INT32_MAX ||
      (d->shift_by_slot != nullptr && (d->token_to_seq == nullptr || d->state_slots == nullptr))) {
    return invalid("onecat_rope_angles_fp32: invalid arguments");
  }
  const int32_t total = d->num_tokens * d->num_pairs;
  return on_stream(stream, "onecat_rope_angles_fp32", [&](cudaStream_t s, int) {
    rope_angles_kernel<<<static_cast<unsigned>(ceil_div(total, 128)), 128, 0, s>>>(
        d->positions, d->pair_axis, d->inv_freq_fp32, reinterpret_cast<float2*>(d->out_cos_sin_fp32),
        SlotShift{d->token_to_seq, d->state_slots, d->shift_by_slot}, total, d->num_axes, d->num_pairs);
  });
}

OnecatStatus onecat_head_linear_pack_int8(const OnecatHeadLinearPackDesc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_head_linear_pack_int8: null descriptor");
  if (d->num_heads <= 0) return ONECAT_OK;
  if (d->src_fp32 == nullptr || d->weight_packed == nullptr || !aligned16({d->weight_packed}) || d->in_dim <= 0 ||
      d->in_dim > kMaxIn || d->in_dim % 32 != 0 || d->out_dim <= 0 || d->out_dim % kLinearOut != 0) {
    return invalid("onecat_head_linear_pack_int8: invalid arguments");
  }
  const int64_t numbers = static_cast<int64_t>(d->num_heads) * d->out_dim * d->in_dim;
  const PackParams p{d->src_fp32,   static_cast<uint4*>(d->weight_packed),
                     head_scales(d->weight_packed, numbers),
                     d->head_stride, d->out_stride,
                     d->in_stride,  d->in_dim,
                     d->out_dim,    d->factor};
  return on_stream(stream, "onecat_head_linear_pack_int8", [&](cudaStream_t s, int) {
    head_linear_pack_kernel<<<static_cast<unsigned>(numbers / (kTileOut * kPieceIn)), 32, 0, s>>>(p);
  });
}

OnecatStatus onecat_head_linear_int8(const OnecatHeadLinearDesc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_head_linear_int8: null descriptor");
  if (d->num_tokens <= 0) return ONECAT_OK;
  if (d->input_fp16 == nullptr || d->weight_packed == nullptr || d->output_fp16 == nullptr || d->num_heads <= 0 ||
      !aligned16({d->input_fp16, d->weight_packed, d->output_fp16}) || d->in_dim <= 0 || d->in_dim > kMaxIn ||
      d->in_dim % 32 != 0 || d->out_dim <= 0 || d->out_dim % kLinearOut != 0 ||
      (d->rotary_dim != 0 && (d->rotary_dim != 2 * kPairs || d->rope_cos_sin_fp32 == nullptr))) {
    return invalid("onecat_head_linear_int8: invalid arguments");
  }
  const HeadLinearParams p{static_cast<const uint2*>(d->input_fp16),
                           static_cast<const uint4*>(d->weight_packed),
                           head_scales(d->weight_packed, static_cast<int64_t>(d->num_heads) * d->out_dim * d->in_dim),
                           reinterpret_cast<const float2*>(d->rope_cos_sin_fp32),
                           static_cast<__half*>(d->output_fp16),
                           d->num_tokens,
                           d->num_heads,
                           d->in_dim,
                           d->out_dim,
                           d->rotary_dim};
  OnecatStatus status = ONECAT_OK;
  const OnecatStatus launched = on_stream(stream, "onecat_head_linear_int8", [&](cudaStream_t s, int dev) {
    if (d->num_tokens > 64) {
      status = launch_head_linear<4, 8, 2>(p, s, dev);
    } else if (d->num_tokens > 8) {
      status = launch_head_linear<2, 8, 4>(p, s, dev);
    } else if (2 * d->num_heads * (d->out_dim / kLinearOut) > kSms) {
      status = launch_head_linear<1, 8, 4>(p, s, dev);
    } else {  // The SMs have room for smaller blocks, and few of them have to ask for more at a time.
      status = launch_head_linear<1, 4, 8>(p, s, dev);
    }
  });
  return status != ONECAT_OK ? status : launched;
}

OnecatStatus onecat_attn_mla_sparse_row_write_int4(const OnecatMlaSparseRowWriteDesc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_attn_mla_sparse_row_write_int4: null descriptor");
  if (d->num_tokens <= 0) return ONECAT_OK;
  const bool paged = d->block_table != nullptr;
  RowTiers tiers{};
  if (d->kv_raw_fp16 == nullptr || d->latent_norm_fp16 == nullptr || d->rope_cos_sin_fp32 == nullptr ||
      d->token_to_seq == nullptr || d->positions == nullptr || d->slot_rows < 0 || d->slot_ring < 0 ||
      d->slot_base < 0 || !is_bank(d->latent_u4, d->rotary_u8, d->scales_fp32) ||
      !aligned16({d->kv_raw_fp16, d->latent_norm_fp16}) ||
      (d->slot_rows + d->slot_ring > 0 && d->state_slots == nullptr) ||
      (paged ? (d->max_blocks_per_seq <= 0 || d->block_size <= 0) : d->slot_rows == 0) ||
      !tiers_of(d->tiers, &tiers)) {
    return invalid("onecat_attn_mla_sparse_row_write_int4: invalid arguments");
  }
  const RowWriteParams p{static_cast<const uint4*>(d->kv_raw_fp16),
                         static_cast<const uint4*>(d->latent_norm_fp16),
                         reinterpret_cast<const float2*>(d->rope_cos_sin_fp32),
                         bank_of(d->latent_u4, d->rotary_u8, d->scales_fp32),
                         d->block_table,
                         d->state_slots,
                         d->token_to_seq,
                         d->positions,
                         d->max_blocks_per_seq,
                         d->block_size,
                         d->slot_base,
                         d->slot_rows,
                         FineRows{d->slot_base, d->slot_rows, d->slot_ring},
                         d->norm_eps,
                         d->opens_group != 0,
                         tiers};
  return on_stream(stream, "onecat_attn_mla_sparse_row_write_int4", [&](cudaStream_t s, int) {
    mla_sparse_row_write_kernel<<<static_cast<unsigned>(d->num_tokens), 32, 0, s>>>(p);
  });
}

OnecatStatus onecat_attn_mla_sparse_row_copy_int4(const OnecatMlaSparseRowCopyDesc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_attn_mla_sparse_row_copy_int4: null descriptor");
  if (d->num_runs <= 0 || d->max_rows <= 0) return ONECAT_OK;
  if (!is_bank(d->latent_u4, d->rotary_u8, d->scales_fp32) || d->runs == nullptr) {
    return invalid("onecat_attn_mla_sparse_row_copy_int4: invalid arguments");
  }
  const dim3 grid(static_cast<unsigned>(d->max_rows), static_cast<unsigned>(d->num_runs));
  return on_stream(stream, "onecat_attn_mla_sparse_row_copy_int4", [&](cudaStream_t s, int) {
    mla_sparse_row_copy_kernel<<<grid, 20, 0, s>>>(bank_of(d->latent_u4, d->rotary_u8, d->scales_fp32), d->runs);
  });
}

OnecatStatus onecat_attn_mla_sparse_row_list(const OnecatMlaSparseRowListDesc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_attn_mla_sparse_row_list: null descriptor");
  if (d->num_tokens <= 0) return ONECAT_OK;
  const int32_t lead = d->ring_len > 0 ? kRingEntries : 0;
  RowTiers tiers{};
  if (d->topk_tokens == nullptr || d->block_table == nullptr || d->state_slots == nullptr ||
      d->token_to_seq == nullptr || d->positions == nullptr || d->row_lists == nullptr || d->row_counts == nullptr ||
      !aligned16({d->row_counts}) || d->top_k <= 0 || d->top_k > kMaxPicks || d->max_blocks_per_seq <= 0 ||
      d->block_size <= 0 || (d->block_size & (d->block_size - 1)) != 0 || d->fine_base < 0 || d->fine_rows < 0 ||
      d->fine_last < 0 || d->fine_last > d->fine_ring || d->ring_base < 0 || d->ring_len < 0 ||
      (lead > 0 && d->ring_len < kRingEntries / 2) ||
      d->list_stride < lead + d->top_k + std::min(d->top_k, d->fine_rows + d->fine_last) ||
      !tiers_of(d->tiers, &tiers)) {
    return invalid("onecat_attn_mla_sparse_row_list: invalid arguments");
  }
  const RowListParams p{d->topk_tokens,
                        d->block_table,
                        d->state_slots,
                        d->token_to_seq,
                        d->positions,
                        d->row_lists,
                        reinterpret_cast<int4*>(d->row_counts),
                        d->top_k,
                        d->topk_stride == 0 ? d->top_k : std::max(0, d->topk_stride),
                        d->list_stride,
                        d->max_blocks_per_seq,
                        __builtin_ctz(static_cast<unsigned>(d->block_size)),
                        FineRows{d->fine_base, d->fine_rows, d->fine_ring},
                        d->fine_last,
                        d->ring_base,
                        d->ring_len,
                        tiers};
  return on_stream(stream, "onecat_attn_mla_sparse_row_list", [&](cudaStream_t s, int) {
    mla_sparse_row_list_kernel<<<static_cast<unsigned>(d->num_tokens), 256, 0, s>>>(p);
  });
}

OnecatStatus onecat_attn_mla_sparse_row_fetch_int4(const OnecatMlaSparseRowFetchDesc* d, OnecatStream stream) {
  constexpr unsigned kBlocks = 64;  // per bank, 8 rows of each under way
  if (d == nullptr) return invalid("onecat_attn_mla_sparse_row_fetch_int4: null descriptor");
  RowTiers tiers{};
  if (d->banks == nullptr || d->num_banks <= 0 || d->num_banks > kMaxBanks || !tiers_of(d->tiers, &tiers) ||
      tiers.places == nullptr) {
    return invalid("onecat_attn_mla_sparse_row_fetch_int4: invalid arguments");
  }
  RowFetchParams p{};
  for (int32_t i = 0; i < d->num_banks; ++i) {
    const OnecatMlaSparseRowBank& bank = d->banks[i];
    if (!is_bank(bank.latent_u4, bank.rotary_u8, bank.scales_fp32)) {
      return invalid("onecat_attn_mla_sparse_row_fetch_int4: invalid bank");
    }
    p.banks[i] = bank_of(bank.latent_u4, bank.rotary_u8, bank.scales_fp32);
  }
  p.missed = tiers.missed;
  p.state = tiers.state;
  const dim3 grid(kBlocks, static_cast<unsigned>(d->num_banks));
  return on_stream(stream, "onecat_attn_mla_sparse_row_fetch_int4", [&](cudaStream_t s, int) {
    mla_sparse_row_fetch_kernel<<<grid, 256, 0, s>>>(p);
  });
}

OnecatStatus onecat_kv_block_copy_many(const OnecatKvBlockCopyManyDesc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_kv_block_copy_many: null descriptor");
  if (d->num_pairs <= 0 || d->num_arrays <= 0) return ONECAT_OK;
  RowTiers tiers{};
  if (d->arrays == nullptr || d->src_blocks == nullptr || d->dst_blocks == nullptr || d->num_arrays > 65535 ||
      !tiers_of(d->tiers, &tiers) ||
      (tiers.places != nullptr && (d->block_size <= 0 || d->num_groups <= 0 || d->tiers->cache_group != 0 ||
                                   static_cast<int64_t>(d->num_groups) * d->tiers->ram_rows >= UINT32_MAX))) {
    return invalid("onecat_kv_block_copy_many: invalid arguments");
  }
  const dim3 grid(static_cast<unsigned>(d->num_pairs), static_cast<unsigned>(d->num_arrays));
  return on_stream(stream, "onecat_kv_block_copy_many", [&](cudaStream_t s, int) {
    kv_block_copy_many_kernel<<<grid, 256, 0, s>>>(BlockCopyParams{d->arrays, d->src_blocks, d->dst_blocks});
    if (tiers.places == nullptr) return;
    const RowDropParams p{d->dst_blocks, d->num_pairs, d->block_size, d->num_groups, d->tiers->ram_rows, tiers};
    const int64_t rows = static_cast<int64_t>(d->num_pairs) * d->num_groups * d->block_size;
    mla_sparse_row_drop_kernel<<<static_cast<unsigned>((rows + 255) / 256), 256, 0, s>>>(p);
  });
}

OnecatStatus onecat_attn_rotary_index_prep_int8(const OnecatRotaryIndexPrepDesc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_attn_rotary_index_prep_int8: null descriptor");
  if (d->num_tokens <= 0) return ONECAT_OK;
  if (d->k_raw_fp16 == nullptr || d->k_norm_weight_fp32 == nullptr || d->k_norm_bias_fp32 == nullptr ||
      d->weights_raw_fp16 == nullptr || d->rope_cos_sin_fp32 == nullptr || d->q_raw_fp16 == nullptr ||
      d->q_out_i8 == nullptr ||
      d->k_cache_i8 == nullptr || d->k_scales_fp32 == nullptr || d->q_weights_out_fp32 == nullptr ||
      d->block_table == nullptr || d->token_to_seq == nullptr || d->positions == nullptr || d->idx_heads <= 0 ||
      d->idx_heads > 32 || d->max_blocks_per_seq <= 0 || d->block_size <= 0) {
    return invalid("onecat_attn_rotary_index_prep_int8: invalid arguments");
  }
  const IndexPrepParams p{static_cast<const uint16_t*>(d->k_raw_fp16),
                          d->k_norm_weight_fp32,
                          d->k_norm_bias_fp32,
                          static_cast<const uint16_t*>(d->weights_raw_fp16),
                          reinterpret_cast<const float2*>(d->rope_cos_sin_fp32),
                          static_cast<const uint32_t*>(d->q_raw_fp16),
                          static_cast<uint8_t*>(d->q_out_i8),
                          static_cast<uint8_t*>(d->k_cache_i8),
                          reinterpret_cast<float2*>(d->k_scales_fp32),
                          d->q_weights_out_fp32,
                          d->block_table,
                          d->token_to_seq,
                          d->positions,
                          d->idx_heads,
                          d->max_blocks_per_seq,
                          d->block_size,
                          d->norm_eps,
                          d->weights_scale};
  return on_stream(stream, "onecat_attn_rotary_index_prep_int8", [&](cudaStream_t s, int) {
    rotary_index_prep_kernel<<<static_cast<unsigned>(d->num_tokens), 128, 0, s>>>(p);
  });
}

OnecatStatus onecat_residual_gate_fp16(const OnecatResidualGateDesc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_residual_gate_fp16: null descriptor");
  if (d->num_tokens <= 0) return ONECAT_OK;
  if (d->base_fp16 == nullptr || d->weight_fp32 == nullptr || d->h_inout_fp16 == nullptr || d->hidden_size <= 0 ||
      d->hidden_size % 8 != 0 || !aligned16({d->base_fp16, d->weight_fp32, d->h_inout_fp16})) {
    return invalid("onecat_residual_gate_fp16: invalid arguments");
  }
  const GateParams p{static_cast<const uint4*>(d->base_fp16),
                     reinterpret_cast<const float4*>(d->weight_fp32),
                     d->bias_fp32,
                     static_cast<uint4*>(d->h_inout_fp16),
                     d->hidden_size,
                     d->norm_eps};
  return on_stream(stream, "onecat_residual_gate_fp16", [&](cudaStream_t s, int) {
    residual_gate_kernel<<<static_cast<unsigned>(d->num_tokens), 256, 0, s>>>(p);
  });
}

int32_t onecat_attn_mla_sparse_int4_max_heads(void) { return kHeads; }

OnecatStatus onecat_attn_mla_sparse_int4_workspace_bytes(int32_t num_tokens, int32_t num_heads, int32_t list_stride,
                                                         size_t* out_bytes) {
  if (out_bytes == nullptr || num_tokens < 0 || num_heads < 0 || num_heads > kHeads || list_stride < 0) {
    return invalid("onecat_attn_mla_sparse_int4_workspace_bytes: invalid arguments");
  }
  // Smaller steps and shorter lists may use more splits per token, so take the largest need of all.
  size_t most = 0;
  for (int32_t t = 1; t <= std::min(num_tokens, kSms); ++t) {
    for (int32_t entries = 1; entries <= list_stride; entries += kStep) {
      most = std::max(most, workspace_bytes(splits_for(t, entries), t, num_heads));
    }
    most = std::max(most, workspace_bytes(splits_for(t, list_stride), t, num_heads));
    most = std::max(most, workspace_bytes(std::min(kMaxSplits, kSms / t), t, num_heads));  // blocks with all at once
  }
  *out_bytes = most;
  return ONECAT_OK;
}

OnecatStatus onecat_attn_mla_sparse_int4(const OnecatMlaSparseInt4Desc* d, OnecatStream stream) {
  if (d == nullptr) return invalid("onecat_attn_mla_sparse_int4: null descriptor");
  if (d->num_tokens <= 0) return ONECAT_OK;
  if (d->q_fp16 == nullptr || d->row_lists == nullptr || d->row_counts == nullptr || d->out_fp16 == nullptr ||
      !is_bank(d->latent_u4, d->rotary_u8, d->scales_fp32) ||
      !aligned16({d->q_fp16, d->row_counts, d->out_fp16, d->workspace}) || d->num_heads <= 0 || d->num_heads > kHeads ||
      (d->ring_entries != 0 && d->ring_entries != kRingEntries) || (d->with_ring != 0 && d->ring_entries == 0) ||
      d->list_stride <= d->ring_entries || !std::isfinite(d->softmax_scale) || !std::isfinite(d->typical_scale) ||
      d->typical_scale <= 0.0f) {
    return invalid("onecat_attn_mla_sparse_int4: invalid arguments");
  }
  const int32_t entries = d->list_stride - (d->with_ring != 0 ? 0 : d->ring_entries);
  const auto has_room = [&](int32_t splits) {
    return d->workspace != nullptr && d->workspace_bytes >= workspace_bytes(splits, d->num_tokens, d->num_heads);
  };
  int32_t warps = d->list_stride % 4 == 0 && aligned16({d->row_lists}) ? warps_at_once(d->num_tokens, entries) : 0;
  int32_t splits = warps > 0 ? ceil_div(entries, 16 * warps) : 0;
  if (warps == 0 || !has_room(splits)) {
    warps = 0;
    splits = splits_for(d->num_tokens, entries);
    if (!has_room(splits)) splits = 1;
  }

  AttentionParams p{};
  p.q = static_cast<const uint4*>(d->q_fp16);
  p.rows = bank_of(d->latent_u4, d->rotary_u8, d->scales_fp32);
  p.lists = d->row_lists;
  p.counts = reinterpret_cast<const int4*>(d->row_counts);
  p.out = static_cast<uint4*>(d->out_fp16);
  p.split_lse = static_cast<float*>(d->workspace);
  const size_t behind = lse_bytes(splits, d->num_tokens, d->num_heads);
  p.split_out = splits > 1 ? reinterpret_cast<uint4*>(static_cast<uint8_t*>(d->workspace) + behind) : p.out;
  p.heads = d->num_heads;
  p.stride = d->list_stride;
  p.ring_entries = d->ring_entries;
  p.with_ring = d->with_ring;
  p.splits = splits;
  p.score_scale = d->softmax_scale * kLog2E;
  p.unit = 1.0f / d->typical_scale;
  switch (warps) {
    case 8: return launch_at_once<8>(p, d->num_tokens, stream);
    case 10: return launch_at_once<10>(p, d->num_tokens, stream);
    case 12: return launch_at_once<12>(p, d->num_tokens, stream);
    case 14: return launch_at_once<14>(p, d->num_tokens, stream);
    case 16: return launch_at_once<16>(p, d->num_tokens, stream);
    default: break;
  }
  return splits > 1 ? launch_in_steps<true>(p, d->num_tokens, stream)
                    : launch_in_steps<false>(p, d->num_tokens, stream);
}

}  // extern "C"
