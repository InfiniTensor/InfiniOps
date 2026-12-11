#pragma once
#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support add_v2(
    const Context &ctx, const Tensor &input, const Tensor &other,
    const Tensor &out, double) {
  if (ctx.device.type() == Device::Type::kCpu) {
    if (ctx.device.index() != 0 || ctx.stream)
      return Support::No("pinned CPU Add requires device 0 and null stream");
    return Support::Yes();
  }
  if (ctx.device.type() != Device::Type::kNvidia)
    return Support::No("pinned Add device is unavailable");
  constexpr auto max_elements =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (out.numel() > max_elements)
    return Support::No("pinned NVIDIA Add exceeds the kernel index range");
  // The pinned device kernel declares all three pointers restricted.
  if (out.numel() && out.data() && (out.data() == input.data() || out.data() == other.data()))
    return Support::No("pinned NVIDIA Add requires disjoint output storage");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
