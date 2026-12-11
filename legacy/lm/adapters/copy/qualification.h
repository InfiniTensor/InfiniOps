#pragma once
#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support copy_v1(
    const Context &ctx, const Tensor &, const Tensor &out, bool) {
  if (ctx.device.type() != Device::Type::kNvidia)
    return Support::No("pinned Copy device is unavailable");
  constexpr auto max_elements =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (out.numel() > max_elements)
    return Support::No("pinned NVIDIA Copy exceeds the kernel index range");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
