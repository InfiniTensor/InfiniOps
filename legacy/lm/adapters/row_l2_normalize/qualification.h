#pragma once
#include <infini/ops/runtime.h>
#include "../../../../providers/lm_native/src/native/cpu/dense_view.h"

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support row_l2_normalize_v1(
    const Context &context, const Tensor &input, const Tensor &out, double) {
  if (context.device.type() != Device::Type::kCpu || context.device.index() != 0 ||
      context.stream)
    return Support::No("pinned row L2 normalization requires CPU device 0 and null stream");
  if (!cpu_dense_view::DisjointOrSameContiguous(input, out))
    return Support::No("pinned row L2 normalization requires contiguous aligned storage");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
