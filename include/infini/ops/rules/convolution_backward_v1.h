#pragma once

#include <infini/ops/rules/convolution_v1.h>

#include <array>
#include <optional>

namespace infini::ops::rules {

template <unsigned Version, class Args, class Attrs>
Support convolution_backward(const Context &ctx, const Args &a, const Attrs &attrs,
                              bool require_storage, bool) {
  static_assert(Version == 1, "unsupported convolution backward rule version");
  if (a.input.ndim() != 4 || a.input.dtype() != DataType::kFloat32 ||
      !a.input.numel() || !a.weight.numel() || !a.grad_out.numel())
    return Support::No("convolution backward requires nonempty rank-four FP32 tensors");
  struct ForwardShape {
    const Tensor &input;
    const Tensor &weight;
    std::optional<Tensor> bias;
    const Tensor &out;
  };
  auto support = convolution<1>(ctx, ForwardShape{a.input, a.weight, std::nullopt, a.grad_out},
                                attrs, require_storage, false);
  if (!support) return support;
  const std::array<const Tensor *, 3> reads{&a.grad_out, &a.input, &a.weight};
  for (const auto *tensor : reads)
    if (tensor->device() != ctx.device) return Support::No("convolution backward devices must agree");

  const std::array<const Tensor *, 3> writes{a.grad_input ? &*a.grad_input : nullptr,
      a.grad_weight ? &*a.grad_weight : nullptr, a.grad_bias ? &*a.grad_bias : nullptr};
  const auto bias_shape = Tensor::Shape{a.weight.size(0)};
  const std::array<Tensor::ShapeView, 2> operand_shapes{a.input.shape(), a.weight.shape()};
  for (std::size_t i = 0; i < writes.size(); ++i) {
    if (!writes[i]) continue;
    const bool shape_matches = i < operand_shapes.size() ? writes[i]->shape() == operand_shapes[i]
                                                        : writes[i]->shape() == bias_shape;
    if (!shape_matches || writes[i]->dtype() != a.input.dtype() || writes[i]->device() != ctx.device)
      return Support::No("convolution backward output shape, dtype or device mismatch");
    support = stateful_detail::view(*writes[i], true, require_storage);
    if (!support) return support;
    for (const auto *read : reads) {
      support = stateful_detail::relationship(*read, *writes[i], require_storage);
      if (!support) return support;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (!writes[j]) continue;
      support = stateful_detail::relationship(*writes[j], *writes[i], require_storage);
      if (!support) return support;
    }
  }
  return Support::Yes();
}

} // namespace infini::ops::rules
