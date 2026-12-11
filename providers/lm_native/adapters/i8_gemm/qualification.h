#pragma once
#include <infini/ops/runtime.h>

#include <optional>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support i8_gemm_v1(
    const Context &context, const Tensor &c, const Tensor &a, const Tensor &a_scale,
    const Tensor &b, const Tensor &b_scale, const std::optional<Tensor> &bias) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned I8 GEMM requires NVIDIA");
  for (const auto *tensor : {&c, &a, &a_scale, &b, &b_scale})
    if (!tensor->data())
      return Support::No("pinned I8 GEMM preparation requires operand storage");
  if (bias && !bias->data())
    return Support::No("pinned I8 GEMM preparation requires bias storage");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
