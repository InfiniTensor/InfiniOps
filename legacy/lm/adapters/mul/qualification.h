#pragma once
#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support mul_tensor_v1(
    const Context &ctx, const Tensor &input, const Tensor &other, const Tensor &out) {
  if (ctx.device.type() == Device::Type::kCpu) {
    if (ctx.device.index() != 0 || ctx.stream)
      return Support::No("pinned CPU Mul requires device 0 and null stream");
    return Support::Yes();
  }
  if (ctx.device.type() != Device::Type::kNvidia)
    return Support::No("pinned tensor Mul device is unavailable");
  constexpr auto max_elements =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (out.numel() > max_elements)
    return Support::No("pinned NVIDIA tensor Mul exceeds the kernel index range");
  if (out.numel() && out.data() && (out.data() == input.data() || out.data() == other.data()))
    return Support::No("pinned NVIDIA tensor Mul requires disjoint output storage");
  return Support::Yes();
}

INFINIOPS_INTERNAL inline Support mul_scalar_v1(
    const Context &ctx, const Tensor &, const Tensor &, double) {
  if (ctx.device.type() == Device::Type::kCpu) {
    if (ctx.device.index() != 0 || ctx.stream)
      return Support::No("pinned CPU scalar Mul requires device 0 and null stream");
    return Support::Yes();
  }
  return ctx.device.type() == Device::Type::kNvidia
             ? Support::Yes()
             : Support::No("pinned scalar Mul device is unavailable");
}
} // namespace infini::ops::compat::native_qualification
