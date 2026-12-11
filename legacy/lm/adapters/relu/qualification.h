#pragma once
#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support relu_v1(const Context &context, const Tensor &,
                                         const Tensor &out) {
  if (context.device.type() == Device::Type::kCpu) {
    if (context.device.index() != 0 || context.stream)
      return Support::No("pinned CPU ReLU requires device 0 and null stream");
    return Support::Yes();
  }
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned ReLU device is unavailable");
  constexpr auto max_elements =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (out.numel() > max_elements)
    return Support::No("pinned NVIDIA ReLU exceeds the kernel index range");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
