#pragma once
#include <infini/ops/runtime.h>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support take_v1(
    const Context &context, const Tensor &input, const Tensor &index,
    const Tensor &out) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned Take requires NVIDIA");
  if ((input.numel() && !input.data()) ||
      (out.numel() && (!index.data() || !out.data())))
    return Support::No("pinned Take preparation requires nonempty storage");
  return Support::Yes();
}
} // namespace infini::ops::compat::native_qualification
