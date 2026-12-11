#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support cast_v1(const Context &context,
                                         const Tensor &input, const Tensor &out) {
  if (context.device.type() == Device::Type::kCpu) {
    if (context.device.index() != 0 || context.stream)
      return Support::No("pinned CPU Cast requires device 0 and null stream");
    // The imported loop indexes a strided input with the output rank.
    if (out.numel() && input.ndim() != out.ndim() && !input.IsContiguous())
      return Support::No("pinned CPU Cast requires matching ranks for a strided input");
    return Support::Yes();
  }
  if (context.device.type() == Device::Type::kNvidia)
    return Support::Yes(); // The registered concrete provider checks its domain.
  return Support::No("pinned Cast device is unavailable");
}
} // namespace infini::ops::compat::native_qualification
