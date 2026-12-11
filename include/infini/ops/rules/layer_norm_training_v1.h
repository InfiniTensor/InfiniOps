#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>
#include <cmath>
#include <optional>

namespace infini::ops::rules {
namespace layer_norm_training_detail {
inline bool data_dtype(DataType dtype) {
  return dtype == DataType::kFloat32 || dtype == DataType::kFloat16 || dtype == DataType::kBFloat16;
}
inline bool contiguous_on(const Tensor &tensor, Device device) {
  return tensor.device() == device && tensor.IsContiguous() && tensor.numel() > 0;
}
inline bool same_shape(const Tensor &a, const Tensor &b) { return a.shape() == b.shape(); }
inline bool vector(const Tensor &tensor, const Tensor &input) {
  return contiguous_on(tensor, input.device()) && tensor.ndim() == 1 &&
         tensor.size(0) == input.size(-1) && tensor.dtype() == input.dtype();
}
inline bool stats(const Tensor &tensor, const Tensor &input) {
  if (!contiguous_on(tensor, input.device()) || tensor.dtype() != DataType::kFloat32 ||
      tensor.ndim() != input.ndim() || tensor.size(-1) != 1) return false;
  for (std::size_t i = 0; i + 1 < input.ndim(); ++i)
    if (tensor.size(i) != input.size(i)) return false;
  return true;
}
inline Support disjoint(const std::vector<const Tensor *> &inputs,
                        const std::vector<const Tensor *> &outputs, bool storage) {
  using namespace unary_detail;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    for (const auto *input : inputs) {
      auto result = validate_storage(*input, *outputs[i], storage, Aliasing::Disjoint);
      if (!result) return result;
    }
    for (std::size_t j = 0; j < i; ++j) {
      auto result = validate_storage(*outputs[j], *outputs[i], storage, Aliasing::Disjoint);
      if (!result) return result;
    }
  }
  return Support::Yes();
}
}

template <unsigned Version, class Args, class Attrs>
Support layer_norm_training(const Context &context, const Args &a, const Attrs &attrs,
                            bool storage, bool) {
  static_assert(Version == 1);
  using namespace layer_norm_training_detail;
  if ((a.input.ndim() != 2 && a.input.ndim() != 3) ||
      !contiguous_on(a.input, context.device) || !data_dtype(a.input.dtype()) ||
      !contiguous_on(a.out, context.device) || !same_shape(a.input, a.out) ||
      a.out.dtype() != a.input.dtype() || !stats(a.mean, a.input) || !stats(a.rstd, a.input) ||
      (a.weight && !vector(*a.weight, a.input)) || (a.bias && !vector(*a.bias, a.input)) ||
      !std::isfinite(attrs.eps) || attrs.eps < 0 ||
      attrs.eps > std::numeric_limits<float>::max() ||
      (attrs.eps > 0 && static_cast<float>(attrs.eps) == 0))
    return Support::No("LayerNormTraining requires nonempty contiguous rank2/3 input, matching affine and FP32 statistics");
  std::vector<const Tensor *> inputs{&a.input};
  if (a.weight) inputs.push_back(&*a.weight);
  if (a.bias) inputs.push_back(&*a.bias);
  return disjoint(inputs, {&a.out, &a.mean, &a.rstd}, storage);
}

template <unsigned Version, class Args, class Attrs>
Support layer_norm_backward(const Context &context, const Args &a, const Attrs &attrs,
                            bool storage, bool) {
  static_assert(Version == 1);
  using namespace layer_norm_training_detail;
  if ((a.input.ndim() != 2 && a.input.ndim() != 3) ||
      !contiguous_on(a.input, context.device) || !data_dtype(a.input.dtype()) ||
      !contiguous_on(a.grad_out, context.device) || !same_shape(a.input, a.grad_out) ||
      a.grad_out.dtype() != a.input.dtype() || !stats(a.mean, a.input) || !stats(a.rstd, a.input) ||
      (a.weight && !vector(*a.weight, a.input)) ||
      bool(a.grad_input) != attrs.need_grad_input || bool(a.grad_weight) != attrs.need_grad_weight ||
      bool(a.grad_bias) != attrs.need_grad_bias ||
      (a.grad_input && (!contiguous_on(*a.grad_input, context.device) ||
                        !same_shape(*a.grad_input, a.input) || a.grad_input->dtype() != a.input.dtype())) ||
      (a.grad_weight && !vector(*a.grad_weight, a.input)) || (a.grad_bias && !vector(*a.grad_bias, a.input)))
    return Support::No("LayerNormBackward metadata or requested gradient outputs are invalid");
  std::vector<const Tensor *> inputs{&a.input, &a.grad_out, &a.mean, &a.rstd}, outputs;
  if (a.weight) inputs.push_back(&*a.weight);
  if (a.grad_input) outputs.push_back(&*a.grad_input);
  if (a.grad_weight) outputs.push_back(&*a.grad_weight);
  if (a.grad_bias) outputs.push_back(&*a.grad_bias);
  return disjoint(inputs, outputs, storage);
}
} // namespace infini::ops::rules
