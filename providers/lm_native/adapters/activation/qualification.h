#pragma once
#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>
#include <string>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support nvidia_disjoint_unary(
    const Context &context, const Tensor &, const Tensor &out) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned unary activation requires NVIDIA");
  constexpr auto max_elements =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (out.numel() > max_elements)
    return Support::No("pinned unary activation exceeds the CUDA kernel index range");
  return Support::Yes();
}

INFINIOPS_INTERNAL inline Support gelu_v1(
    const Context &context, const Tensor &input, const Tensor &out, bool) {
  return nvidia_disjoint_unary(context, input, out);
}

INFINIOPS_INTERNAL inline std::string gelu_legacy_mode(bool tanh_approximation) {
  return tanh_approximation ? "tanh" : "none";
}

INFINIOPS_INTERNAL inline Support quick_gelu_v1(
    const Context &context, const Tensor &, const Tensor &) {
  return context.device.type() == Device::Type::kNvidia
             ? Support::Yes()
             : Support::No("pinned QuickGelu requires NVIDIA");
}
} // namespace infini::ops::compat::native_qualification
