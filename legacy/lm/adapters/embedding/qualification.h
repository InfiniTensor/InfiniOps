#pragma once
#include <infini/ops/runtime.h>
#include "../../../../providers/common/cuda_style/embedding/domain.h"

#include <cstdint>
#include <optional>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support embedding_v1(
    const Context &ctx, const Tensor &input, const Tensor &weight, const Tensor &out,
    std::optional<int64_t>, std::optional<double> max_norm, double, bool, bool) {
  if (ctx.device.type() == Device::Type::kCpu) {
    if (ctx.device.index() != 0 || ctx.stream || max_norm || !input.IsContiguous() ||
        !weight.IsContiguous() || !out.IsContiguous())
      return Support::No("pinned CPU Embedding requires contiguous plain lookup");
    if (out.numel() && (!input.data() || !weight.data() || !out.data()))
      return Support::No("pinned CPU Embedding requires storage at preparation");
    return Support::Yes();
  }
  if (ctx.device.type() != Device::Type::kNvidia)
    return Support::No("pinned Embedding device is unavailable");
  return cuda_style::embedding_domain(input, weight, max_norm.has_value());
}
} // namespace infini::ops::compat::native_qualification
