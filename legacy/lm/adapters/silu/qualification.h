#pragma once
#include <infini/ops/runtime.h>

#include "../../../../providers/common/cuda_style/silu/domain.h"

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support silu_v1(const Context &context,
                                         const Tensor &input, const Tensor &out) {
  if (context.device.type() == Device::Type::kCpu) {
    if (context.device.index() != 0 || context.stream)
      return Support::No("pinned CPU SiLU requires device 0 and null stream");
    return Support::Yes();
  }
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned SiLU device is unavailable");
  return cuda_style::silu_domain(input, out);
}
} // namespace infini::ops::compat::native_qualification
