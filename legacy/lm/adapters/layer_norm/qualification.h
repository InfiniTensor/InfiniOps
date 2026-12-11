#pragma once
#include <infini/ops/runtime.h>

#include <optional>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support layer_norm_v1(
    const Context &context, const Tensor &input, const Tensor &weight,
    const std::optional<Tensor> &bias, const Tensor &out, float) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned LayerNorm requires NVIDIA");
  if (out.numel() && (!input.data() || !weight.data() || !out.data() ||
                      (bias && !bias->data())))
    return Support::No("pinned LayerNorm preparation requires nonempty storage");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
