// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 1.0 SM80 SyAv IMMA GEMM instantiations (t2, t2p5, t3).
#include "fitq_gemm.cuh"

namespace onecat::fitq::detail {
FITQ_DEFINE_GEMM_DISPATCH(Code::kT2)
FITQ_DEFINE_GEMM_DISPATCH(Code::kT2p5)
FITQ_DEFINE_GEMM_DISPATCH(Code::kT3)
}  // namespace onecat::fitq::detail
