#pragma once
// Private qualification of the locked native implementations. This is not a
// mathematical contract or an installed provider-SDK dependency. The generated
// bridge calls it only after the public contract's metadata validation.
#include <infini/ops/rules/rms_norm_v1.h>

#include <cstdint>
#include <limits>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support
rms_norm_v1(const Context &context, const Tensor &input, const Tensor &weight,
            const Tensor &out, float /*eps*/) {
  if (context.device.type() == Device::Type::kCpu) {
    if (context.device.index() != 0 || context.stream)
      return Support::No(
          "pinned CPU RMSNorm requires device 0 and null stream");
    if (input.dtype() != weight.dtype())
      return Support::No(
          "pinned CPU RMSNorm requires equal input/weight dtype");
    return Support::Yes();
  }
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned RMSNorm device is unavailable");
  if (input.dtype() == DataType::kFloat64 ||
      weight.dtype() == DataType::kFloat64)
    return Support::No("pinned NVIDIA RMSNorm does not implement float64");
  // Preserve the original launcher's bounded one-dimensional grid domain.
  const auto rows = out.ndim() == 2
                        ? out.size(0)
                        : rules::rms_detail::multiply(out.size(0), out.size(1));
  if (rows > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    return Support::No(
        "pinned NVIDIA RMSNorm row count exceeds launcher limits");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
