#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support quant_i8_storage_v1(
    const Context &context, const Tensor &x, const Tensor &packed, const Tensor &scale) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned I8 conversion requires NVIDIA");
  if ((x.numel() && (!x.data() || !packed.data())) || !scale.data())
    return Support::No("pinned I8 conversion preparation requires data and scale storage");
  return Support::Yes();
}
INFINIOPS_INTERNAL inline Support per_tensor_quant_i8_v1(
    const Context &context, const Tensor &x, const Tensor &packed, const Tensor &scale, bool) {
  return quant_i8_storage_v1(context, x, packed, scale);
}
} // namespace infini::ops::compat::native_qualification
