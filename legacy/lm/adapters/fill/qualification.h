#pragma once
#include <infini/ops/runtime.h>
#include "../../../../providers/common/cuda_style/fill/domain.h"

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support fill_v1(const Context &context, const Tensor &out,
                                          double) {
  if (context.device.type() == Device::Type::kCpu) {
    if (context.device.index() != 0 || context.stream)
      return Support::No("pinned CPU Fill requires device 0 and null stream");
    return Support::Yes();
  }
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned Fill device is unavailable");
  return cuda_style::fill_domain(out);
}
} // namespace infini::ops::compat::native_qualification
