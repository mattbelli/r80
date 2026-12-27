// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 1.0 SM70 GEMM instantiations for t2p5 and t3.
#include "fitq_gemm.cuh"

namespace onecat::fitq::detail {
FITQ_DEFINE_GEMM_DISPATCH(Code::kT2p5)
FITQ_DEFINE_GEMM_DISPATCH(Code::kT3)

#define FITQ_NO_GEMM(C)                                                                      \
  template <>                                                                                \
  OnecatStatus dispatch_gemm<C>(int, int, int, int, bool, bool, const GemmParams&, int64_t,  \
                                int, cudaStream_t) {                                         \
    onecat::detail::set_last_error("onecat_moe_fitq_forward: code %d has no SM70 kernels",         \
                                   static_cast<int>(C));                                     \
    return ONECAT_ERR_UNSUPPORTED;                                                           \
  }
FITQ_NO_GEMM(Code::kT2)
FITQ_NO_GEMM(Code::kT3p5)
FITQ_NO_GEMM(Code::kT4)
FITQ_NO_GEMM(Code::kT5)
FITQ_NO_GEMM(Code::kT6)
#undef FITQ_NO_GEMM
}  // namespace onecat::fitq::detail
