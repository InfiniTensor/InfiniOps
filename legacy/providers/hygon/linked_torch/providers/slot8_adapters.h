#pragma once

#include "torch/argmax/argmax.h"
#include "torch/cat/cat.h"
#include "torch/fill/fill.h"
#include "torch/gelu/gelu.h"
#include "torch/mul/mul.h"
#include "torch/relu/relu.h"
#include "torch/sigmoid/sigmoid.h"
#include "torch/silu/silu.h"
#include "torch/softmax/softmax.h"
#include "torch/tensor_.h"

#include "../../../../../providers/common/aten/pointwise_execution.h"
#include "../../../../../providers/common/aten/reduction_execution.h"
#include "../../../../../providers/common/aten/tensor_execution.h"

namespace infini::ops {
namespace compat::hygon_aten_detail {
template <Device::Type Dev, class Shape, class Strides>
inline at::Tensor frozen_view(const Tensor &tensor, const Shape &shape,
                              const Strides &strides, DataType dtype, int device) {
  return ToAtenTensor<Dev>(const_cast<void *>(tensor.data()), shape, strides, dtype, device);
}
} // namespace compat::hygon_aten_detail
namespace frozen_aten = compat::hygon_aten_detail;

// These are frozen CPU/Hygon slot-8 adapters. Their original generated stream
// guard excludes both devices. The Hygon Mul's optional guard stays outside in
// HygonStreamMul, exactly as in the indexed assembly.
template <Device::Type Dev>
void Operator<Argmax, Dev, 8>::operator()(const Tensor input,
    const std::optional<std::int64_t> dim, const bool keepdim, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  c10::optional<std::int64_t> at_dim;
  if (dim) at_dim = c10::optional<std::int64_t>{*dim};
  aten::argmax_out(result, self, at_dim, keepdim);
}

template <Device::Type Dev>
void Operator<Cat, Dev, 8>::operator()(const std::vector<Tensor> tensors,
                                      const std::int64_t dim, Tensor out) const {
  const auto device = out.device().index();
  std::vector<at::Tensor> inputs;
  inputs.reserve(tensors.size());
  for (const auto &tensor : tensors)
    inputs.push_back(frozen_aten::frozen_view<Dev>(
        tensor, tensor.shape(), tensor.strides(), tensor.dtype(), device));
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  aten::cat_out(result, inputs, dim);
}

template <Device::Type Dev>
void Operator<Fill, Dev, 8>::operator()(Tensor input, const double value, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  aten::copy_then_fill(result, self, value);
}

template <Device::Type Dev>
void Operator<Fill, Dev, 8>::operator()(Tensor input, const Tensor value, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto at_value = frozen_aten::frozen_view<Dev>(value, value_shape_, value_strides_, value_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  aten::copy_then_fill(result, self, at_value);
}

template <Device::Type Dev>
void Operator<Gelu, Dev, 8>::operator()(const Tensor input,
                                      const std::string approximate, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  aten::gelu(result, self, approximate);
}

template <Device::Type Dev>
void Operator<Mul, Dev, 8>::operator()(Tensor input, const Tensor other, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto at_other = frozen_aten::frozen_view<Dev>(other, other_shape_, other_strides_, other_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  aten::copy_then_mul(result, self, at_other);
}

template <Device::Type Dev>
void Operator<Mul, Dev, 8>::operator()(Tensor input, const double other, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  aten::copy_then_mul(result, self, other);
}

template <Device::Type Dev>
void Operator<Relu, Dev, 8>::operator()(const Tensor input, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  aten::relu(result, self);
}

template <Device::Type Dev>
void Operator<Sigmoid, Dev, 8>::operator()(const Tensor input, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  aten::sigmoid(result, self);
}

template <Device::Type Dev>
void Operator<Silu, Dev, 8>::operator()(const Tensor input, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  aten::silu(result, self);
}

template <Device::Type Dev>
void Operator<Softmax, Dev, 8>::operator()(const Tensor input, const std::int64_t dim,
    const std::optional<DataType> dtype, Tensor out) const {
  const auto device = out.device().index();
  auto self = frozen_aten::frozen_view<Dev>(input, input_shape_, input_strides_, input_type_, device);
  auto result = frozen_aten::frozen_view<Dev>(out, out_shape_, out_strides_, out_type_, device);
  c10::optional<at::ScalarType> at_dtype;
  if (dtype) at_dtype = c10::optional<at::ScalarType>{ToAtenDataType(*dtype)};
  aten::softmax_out(result, self, dim, at_dtype);
}

#ifdef WITH_CPU
template class Operator<Argmax, Device::Type::kCpu, 8>;
template class Operator<Cat, Device::Type::kCpu, 8>;
template class Operator<Fill, Device::Type::kCpu, 8>;
template class Operator<Gelu, Device::Type::kCpu, 8>;
template class Operator<Mul, Device::Type::kCpu, 8>;
template class Operator<Relu, Device::Type::kCpu, 8>;
template class Operator<Sigmoid, Device::Type::kCpu, 8>;
template class Operator<Silu, Device::Type::kCpu, 8>;
template class Operator<Softmax, Device::Type::kCpu, 8>;
#endif
#ifdef WITH_HYGON
template class Operator<Argmax, Device::Type::kHygon, 8>;
template class Operator<Cat, Device::Type::kHygon, 8>;
template class Operator<Fill, Device::Type::kHygon, 8>;
template class Operator<Gelu, Device::Type::kHygon, 8>;
template class Operator<Mul, Device::Type::kHygon, 8>;
template class Operator<Relu, Device::Type::kHygon, 8>;
template class Operator<Sigmoid, Device::Type::kHygon, 8>;
template class Operator<Silu, Device::Type::kHygon, 8>;
template class Operator<Softmax, Device::Type::kHygon, 8>;
#endif
} // namespace infini::ops
