// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ ReLU^2 GEMM instantiations and code dispatch.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). max_lmem == 0B.

#include "fitq_relu2.cuh"

namespace onecat::fitq::relu2 {
namespace {

template <Code C>
OnecatStatus run_code(bool w1, bool decode, const GemmArgs& p, int64_t ctas,
                      int dev, cudaStream_t stream) {
  if (decode) {
    return w1 ? launch_gemm<Shape<C, 8, true, 3, 1>, 5>(p, ctas, dev, stream)
              : launch_gemm<Shape<C, 8, false, 3, 2>, 8>(p, ctas, dev, stream);
  }
  return w1 ? launch_gemm<Shape<C, kPrefillRows, true, 3, 2>, 4>(p, ctas, dev, stream)
            : launch_gemm<Shape<C, kPrefillRows, false, 3, 2>, 4>(p, ctas, dev, stream);
}

}  // namespace

OnecatStatus dispatch_gemm(int32_t code, bool w1, bool decode, const GemmArgs& p,
                           int64_t ctas, int dev, cudaStream_t stream) {
  switch (static_cast<Code>(code)) {
    case Code::kT3:
      return run_code<Code::kT3>(w1, decode, p, ctas, dev, stream);
    default:
      onecat::detail::set_last_error(
          "onecat_moe_fitq_relu2_forward: code id %d is not built", code);
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::fitq::relu2
