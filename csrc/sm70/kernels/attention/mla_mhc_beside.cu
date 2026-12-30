// SPDX-License-Identifier: Apache-2.0
// r80 — The mHC transition in two launches (onecat/ops_mhc_beside.h) exists for sm_80 only.
// Callers see ONECAT_ERR_UNSUPPORTED and keep to onecat_hc_transition_fp32.

#include "onecat/ops_mhc_beside.h"
#include "runtime/internal.hpp"

extern "C" OnecatStatus onecat_hc_transition_streams_fp32(const OnecatHcTransitionDesc*,
                                                          OnecatStream) {
  onecat::detail::set_last_error("onecat_hc_transition_streams_fp32: requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_hc_transition_mixes_fp32(const OnecatHcTransitionDesc*,
                                                        OnecatStream) {
  onecat::detail::set_last_error("onecat_hc_transition_mixes_fp32: requires SM80+ backend");
  return ONECAT_ERR_UNSUPPORTED;
}
