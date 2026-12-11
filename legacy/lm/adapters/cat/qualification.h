#pragma once
#include <infini/ops/runtime.h>
#include <cstdint>
#include <limits>
namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support cat_v1(const Context &context,
    const std::vector<Tensor> &inputs, const Tensor &out, int64_t dim) {
  if (context.device.type() == Device::Type::kCpu)
    return context.device.index() == 0 && !context.stream ? Support::Yes()
        : Support::No("pinned CPU Cat requires device 0 and null stream");
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned Cat device is unavailable");
  const auto axis = dim < 0 ? dim + static_cast<int64_t>(out.ndim()) : dim;
  if (axis == 0 && inputs.size() == 2 && out.numel() && inputs[0].numel() && inputs[1].numel() &&
      out.IsContiguous() && inputs[0].IsContiguous() && inputs[1].IsContiguous())
    return Support::Yes();
  const auto limit = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  for (const auto &input : inputs)
    if (input.dtype() == DataType::kBool || input.numel() > limit)
      return Support::No("pinned Cat Copy child cannot implement this dtype or index range");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
