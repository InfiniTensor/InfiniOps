#pragma once

#include <infini/ops/rules/max_pool2d_v1.h>

#include <optional>

namespace infini::ops::rules {

template <unsigned Version, class Args, class Attrs>
Support max_pool2d_backward(const Context &ctx, const Args &a, const Attrs &attrs,
                           bool require_storage, bool) {
  static_assert(Version == 1, "unsupported MaxPool2dBackward rule version");
  const auto &input = a.input;
  if (input.ndim() != 4 || input.dtype() != DataType::kFloat32 || !input.numel() ||
      a.grad_input.shape() != input.shape() || a.grad_input.dtype() != input.dtype())
    return Support::No("MaxPool2dBackward requires nonempty FP32 NCHW and a matching input gradient");
  struct ForwardShape {
    const Tensor &input;
    const Tensor &out;
    std::optional<Tensor> indices;
  };
  auto status = max_pool2d<1>(ctx, ForwardShape{a.input, a.grad_out, a.indices}, attrs, require_storage, false);
  if (!status) return status;
  if (a.grad_input.device() != ctx.device)
    return Support::No("MaxPool2dBackward input gradient must be on the owning device");
  for (const auto *read : {&a.input, &a.grad_out, &a.indices}) {
    if (read->device() != ctx.device)
      return Support::No("MaxPool2dBackward read tensors must be on the owning device");
    status = stateful_detail::relationship(*read, a.grad_input, require_storage);
    if (!status) return status;
  }
  return stateful_detail::view(a.grad_input, true, require_storage);
}

} // namespace infini::ops::rules
