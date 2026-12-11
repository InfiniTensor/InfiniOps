#pragma once

#include <infini/ops/runtime.h>

#include <limits>

namespace infini::ops::hygon {
// Called after the public RMSNorm contract checks shapes, storage and strides.
inline Support qualify_rms_norm(const Context &context, const Tensor &input,
                               const Tensor &weight, const Tensor &out) {
  if (context.device.type() != Device::Type::kHygon)
    return Support::No("Hygon pilot device mismatch");
  const auto supported = [](DataType dtype) {
    return dtype == DataType::kFloat32 || dtype == DataType::kFloat16 ||
           dtype == DataType::kBFloat16;
  };
  if (!supported(input.dtype()) || !supported(weight.dtype()) || out.dtype() != input.dtype())
    return Support::No("Hygon RMSNorm requires FP32, FP16 or BF16 storage");
  const auto batch = out.size(0);
  const auto heads = out.ndim() == 3 ? out.size(1) : 1;
  if (!batch || !heads)
    return Support::No("fixed Hygon launcher empty-row domain is not qualified");
  constexpr auto max_rows = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (batch > max_rows / heads)
    return Support::No("Hygon RMSNorm exceeds the native row grid limit");
  // Public rules admit exact input aliasing; the prepared submission has a
  // dedicated single-pointer kernel for that binding. Weight must stay read-only.
  if (out.data() && out.data() == weight.data())
    return Support::No("Hygon RMSNorm requires output disjoint from weight");
  return Support::Yes();
}
} // namespace infini::ops::hygon
