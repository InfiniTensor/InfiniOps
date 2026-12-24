#pragma once
#include <infini/ops/rules/reduction_axis_v1.h>

#include <optional>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support softmax(
    const Context &context, const Tensor &input, const Tensor &out, std::int64_t dim) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned Softmax requires NVIDIA");
  if (input.dtype() != out.dtype())
    return Support::No("Softmax requires matching storage types");
  std::size_t axis = 0;
  if (!rules::reduction_detail::axis_index(input, dim, axis))
    return Support::No("pinned NVIDIA Softmax axis is out of range");
  const auto width = input.size(axis);
  constexpr std::size_t max_rows = std::size_t{65535} * 65535;
  if (width && out.numel() / width > max_rows)
    return Support::No("pinned NVIDIA Softmax exceeds the row grid limit");
  return Support::Yes();
}

INFINIOPS_INTERNAL inline Support sum(
    const Context &context, const Tensor &input, const Tensor &out,
    const std::optional<std::vector<std::int64_t>> &, bool) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned Sum requires NVIDIA");
  if (!input.data() || !out.data())
    return Support::No("pinned Sum preparation requires storage");
  return Support::Yes();
}

INFINIOPS_INTERNAL inline Support argmax(
    const Context &context, const Tensor &input, const Tensor &out,
    std::optional<std::int64_t>, bool) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned Argmax requires NVIDIA");
  if (input.dtype() != DataType::kFloat16 && input.dtype() != DataType::kBFloat16 &&
      input.dtype() != DataType::kFloat32)
    return Support::No("pinned NVIDIA Argmax requires float16, bfloat16 or float32 input");
  if (!input.data() || !out.data())
    return Support::No("pinned NVIDIA Argmax preparation requires storage");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
