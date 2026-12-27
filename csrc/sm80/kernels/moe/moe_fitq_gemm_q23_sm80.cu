// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 1.0 SM80 Split-Trellis IMMA GEMM instantiations (t3p5, t4).
#include "fitq_gemm.cuh"

namespace onecat::fitq::detail {
FITQ_DEFINE_GEMM_DISPATCH(Code::kT3p5)
FITQ_DEFINE_GEMM_DISPATCH(Code::kT4)
}  // namespace onecat::fitq::detail
