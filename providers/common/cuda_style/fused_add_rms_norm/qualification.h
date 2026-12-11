#pragma once
#include <infini/ops/runtime.h>

#include <limits>
#include <optional>

namespace infini::ops::cuda_style {
INFINIOPS_INTERNAL inline Support qualify_fused_add_rms_norm_layout(
    const Tensor &input, const Tensor &residual,
    const std::optional<Tensor> &weight) {
  if (input.ndim() < 2 || !input.size(-1))
    return Support::No("pinned fused residual RMS requires rank at least two and positive width");
  const auto rows = input.numel() / input.size(-1);
  if (!rows || rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("pinned fused residual RMS row count exceeds its launch domain");
  if (input.stride(-1) != 1 || residual.stride(-1) != 1 ||
      (weight && weight->stride(0) != 1))
    return Support::No("pinned fused residual RMS requires contiguous normalized axes and weight");
  for (const auto *tensor : {&input, &residual})
    for (std::size_t i = 0; i + 2 < tensor->ndim(); ++i) {
      const auto stride = static_cast<std::size_t>(tensor->stride(i + 1));
      if ((stride && tensor->size(i + 1) > std::numeric_limits<std::size_t>::max() / stride) ||
          static_cast<std::size_t>(tensor->stride(i)) != tensor->size(i + 1) * stride)
        return Support::No("pinned fused residual RMS requires uniformly strided rows");
    }
  if (!input.data() || !residual.data() || (weight && !weight->data()))
    return Support::No("pinned fused residual RMS preparation requires storage");
  return Support::Yes();
}

INFINIOPS_INTERNAL inline Support qualify_nvidia_fused_add_rms_norm(
    const Context &context, const Tensor &input, const Tensor &residual,
    const std::optional<Tensor> &weight) {
  if (context.device.type() != Device::Type::kNvidia || input.ndim() < 2)
    return Support::No("pinned fused residual RMS requires NVIDIA and rank at least two");
  return qualify_fused_add_rms_norm_layout(input, residual, weight);
}
} // namespace infini::ops::cuda_style
