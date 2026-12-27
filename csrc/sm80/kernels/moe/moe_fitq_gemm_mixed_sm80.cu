// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — FITQ 2.0 SM80 kernels for experts with codes of their own: one launch for a small
// step, and the GEMMs of gate/up and of down for the others.
#include "fitq_flow.cuh"
#include "fitq_rows_gemm.cuh"

namespace onecat::fitq::detail {
namespace {

constexpr int kHidden = 6144;

template <bool kDown>
OnecatStatus launch_rows(int intermediate, const GemmParams& p, int64_t max_tiles, int dev,
                         cudaStream_t stream) {
  return with_intermediate(intermediate, [&](auto n) {
    constexpr int kI = decltype(n)::value;
    return launch_mixed_rows<MixedRows<kDown ? kI : kHidden, kDown ? kHidden : kI, !kDown>>(p, max_tiles, dev, stream);
  });
}

}  // namespace

OnecatStatus dispatch_mixed_gemm(int hidden, int intermediate, bool down, bool is_block,
                                 const GemmParams& p, int64_t max_tiles, int dev, cudaStream_t stream) {
  if (hidden != kHidden || is_block) {
    onecat::detail::set_last_error(
        "onecat_moe_fitq_forward: codes per expert need hidden_size 6144 and act_mode 0, not %d "
        "and %d", hidden, is_block ? 1 : 0);
    return ONECAT_ERR_UNSUPPORTED;
  }
  return (down ? launch_rows<true> : launch_rows<false>)(intermediate, p, max_tiles, dev, stream);
}

OnecatStatus launch_flow(int64_t tokens, int intermediate, const FlowParams& f, cudaStream_t stream) {
  const auto launch = [&](auto n, auto parts) {
    constexpr int kI = decltype(n)::value, kParts = decltype(parts)::value;
    using F = Flow<kI, kParts>;
    static_assert(F::kSmemBytes <= 48 * 1024);  // more needs an attribute of the kernel
    const int64_t blocks = int64_t(f.max_tiles) * (F::kGateUpBlocks + F::kDownBlocks);
    fitq_flow_kernel<kI, kParts><<<static_cast<unsigned int>(blocks), F::kThreads, F::kSmemBytes, stream>>>(f);
    return onecat::detail::check_cuda(cudaGetLastError(), "onecat_moe_fitq_forward(one launch)");
  };
  return with_intermediate(intermediate, [&](auto n) {
    return tokens <= kFewTokens ? launch(n, std::integral_constant<int, flow_parts(kFewTokens)>{})
                                : launch(n, std::integral_constant<int, flow_parts(kFewTokens + 1)>{});
  });
}

}  // namespace onecat::fitq::detail
