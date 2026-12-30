// SPDX-License-Identifier: Apache-2.0
// r80 — One step of the residual streams (mHC) of a small decode step in two launches.
// Standalone C ABI header (keeps ops_norm_quant.h untouched for fast incremental builds).
//
// onecat_hc_transition_fp32 holds the next sublayer up until 20 Sinkhorn iterations are done, although
// only the transition after that sublayer reads their result. Here the caller runs them on a stream of
// its own beside the sublayer. Together both calls give the numbers of onecat_hc_transition_fp32, bit
// for bit.
#pragma once

#include "onecat/ops_norm_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

// Most rows of a step that both calls take.
#define ONECAT_HC_BESIDE_MAX_TOKENS 64

// Writes hidden_inout_fp32, collapse_out_fp16 and the partial sums in ws_mixes_fp32. hidden_size has to
// be 5120 and num_tokens at most ONECAT_HC_BESIDE_MAX_TOKENS.
OnecatStatus onecat_hc_transition_streams_fp32(const OnecatHcTransitionDesc* desc,
                                               OnecatStream stream);

// Writes out_pre_fp32, out_post_fp32 and out_comb_fp32 from the partial sums. Has to run behind the
// first call, and before the next transition, expansion or collapse reads the three.
OnecatStatus onecat_hc_transition_mixes_fp32(const OnecatHcTransitionDesc* desc,
                                             OnecatStream stream);

#ifdef __cplusplus
}
#endif
