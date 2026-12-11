#pragma once
#include <infini/ops/runtime.h>
#include <limits>

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline Support moe_topk_v1(
    const Context &context, const Tensor &input, const std::optional<Tensor> &bias,
    const std::optional<Tensor> &padding, const Tensor &weights,
    const Tensor &indices, const Tensor &token_indices) {
  if (context.device.type() != Device::Type::kNvidia)
    return Support::No("pinned MoE routing requires NVIDIA");
  const auto limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  if (input.size(0) > limit || input.size(1) > limit || weights.size(1) > limit ||
      (input.size(0) && weights.size(1) > limit / input.size(0)))
    return Support::No("pinned MoE routing dimensions exceed int32 launch bounds");
  for (const auto *tensor : {&input, &weights, &indices, &token_indices,
                             bias ? &*bias : nullptr, padding ? &*padding : nullptr}) {
    if (!tensor) continue;
    if (!tensor->IsContiguous() || (input.size(0) && !tensor->data()))
      return Support::No("pinned MoE routing requires contiguous storage");
  }
  return Support::Yes();
}
INFINIOPS_INTERNAL inline Support topk_softmax_v1(
    const Context &context, const Tensor &input, const std::optional<Tensor> &bias,
    const std::optional<Tensor> &padding, const Tensor &weights,
    const Tensor &indices, const Tensor &token_indices, bool, float, float) {
  return moe_topk_v1(context, input, bias, padding, weights, indices, token_indices);
}
INFINIOPS_INTERNAL inline Support topk_sigmoid_v1(
    const Context &context, const Tensor &input, const std::optional<Tensor> &bias,
    const std::optional<Tensor> &padding, const Tensor &weights,
    const Tensor &indices, const Tensor &token_indices, bool, double) {
  return moe_topk_v1(context, input, bias, padding, weights, indices, token_indices);
}
INFINIOPS_INTERNAL inline TopkSoftmaxConfig topk_softmax_config_v1(float softcap, float min_sum) {
  return TopkSoftmaxConfig(softcap, min_sum);
}
} // namespace infini::ops::compat::native_qualification
