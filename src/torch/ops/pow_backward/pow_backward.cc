#include "torch/ops/pow_backward/pow_backward.h"

#include <cmath>

#include "torch/instantiate.h"
#include "torch/storage_overlap.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
Operator<PowBackward, kDev, 1>::Operator(const Tensor grad_output,
                                         const Tensor input,
                                         const double scalar,
                                         const bool scalar_is_base,
                                         Tensor grad_input)
    : PowBackward{grad_output, input, scalar, scalar_is_base, grad_input} {}

template <Device::Type kDev>
void Operator<PowBackward, kDev, 1>::operator()(const Tensor grad_output,
                                                const Tensor input,
                                                const double scalar,
                                                const bool scalar_is_base,
                                                Tensor grad_input) const {
  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto at_grad_output = ToAtenTensor<kDev>(
      const_cast<void*>(grad_output.data()), grad_output_shape_,
      grad_output_strides_, grad_output_type_, device_index_);
  auto at_input =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, input_type_, device_index_);
  auto at_grad_input =
      ToAtenTensor<kDev>(grad_input.data(), grad_input_shape_,
                         grad_input_strides_, grad_input_type_, device_index_);

  if (!scalar_is_base_ && scalar_ == 0.0) {
    at_grad_input.zero_();
    return;
  }
  auto at_compute_input = at_input;
  auto at_compute_grad_output = at_grad_output;
  if (at_input.scalar_type() == at::kHalf ||
      at_input.scalar_type() == at::kBFloat16) {
    at_compute_input = at_input.to(at::kFloat);
  }
  if (at_grad_output.scalar_type() == at::kHalf ||
      at_grad_output.scalar_type() == at::kBFloat16) {
    at_compute_grad_output = at_grad_output.to(at::kFloat);
  }

  if (scalar_is_base_) {
    auto at_local_grad = at::pow(scalar_, at_compute_input) * std::log(scalar_);
    auto result = at_compute_grad_output * at_local_grad;
    if (scalar_ == 0.0) {
      result = at::where(at_compute_input >= 0, 0, result);
    }
    at_grad_input.copy_(result);
  } else {
    auto at_local_grad = scalar_ * at::pow(at_compute_input, scalar_ - 1.0);
    at_grad_input.copy_(at_compute_grad_output * at_local_grad);
  }
}

template <Device::Type kDev>
Operator<PowBackward, kDev, 1>::Operator(const Tensor grad_output,
                                         const Tensor input,
                                         const double exponent,
                                         Tensor grad_input)
    : PowBackward{grad_output, input, exponent, grad_input} {}

template <Device::Type kDev>
void Operator<PowBackward, kDev, 1>::operator()(const Tensor grad_output,
                                                const Tensor input,
                                                const double exponent,
                                                Tensor grad_input) const {
  (*this)(grad_output, input, exponent, false, grad_input);
}

template <Device::Type kDev>
Operator<PowBackward, kDev, 1>::Operator(const Tensor grad_output,
                                         const double base,
                                         const Tensor exponent,
                                         Tensor grad_exponent)
    : PowBackward{grad_output, base, exponent, grad_exponent} {}

template <Device::Type kDev>
void Operator<PowBackward, kDev, 1>::operator()(const Tensor grad_output,
                                                const double base,
                                                const Tensor exponent,
                                                Tensor grad_exponent) const {
  (*this)(grad_output, exponent, base, true, grad_exponent);
}

template <Device::Type kDev>
Operator<PowBackward, kDev, 1>::Operator(const Tensor grad_output,
                                         const Tensor input,
                                         const Tensor exponent,
                                         Tensor grad_input,
                                         Tensor grad_exponent)
    : PowBackward{grad_output, input, exponent, grad_input, grad_exponent} {}

template <Device::Type kDev>
void Operator<PowBackward, kDev, 1>::operator()(const Tensor grad_output,
                                                const Tensor input,
                                                const Tensor exponent,
                                                Tensor grad_input,
                                                Tensor grad_exponent) const {
  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto upstream = ToAtenTensor<kDev>(const_cast<void*>(grad_output.data()),
                                     grad_output_shape_, grad_output_strides_,
                                     grad_output_type_, device_index_);
  auto base = ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                                 input_strides_, input_type_, device_index_);
  auto power =
      ToAtenTensor<kDev>(const_cast<void*>(exponent.data()), exponent_shape_,
                         exponent_strides_, exponent_type_, device_index_);
  auto base_grad =
      ToAtenTensor<kDev>(grad_input.data(), grad_input_shape_,
                         grad_input_strides_, grad_input_type_, device_index_);
  auto exponent_grad =
      ToAtenTensor<kDev>(grad_exponent.data(), exponent_shape_,
                         grad_exponent_strides_, exponent_type_, device_index_);
  assert(!StorageSpansOverlap(base_grad, exponent_grad) &&
         "Power gradient outputs must not overlap.");

  const auto compute_type = base.scalar_type() == at::kDouble ||
                                    power.scalar_type() == at::kDouble ||
                                    upstream.scalar_type() == at::kDouble
                                ? at::kDouble
                                : at::kFloat;
  base = base.to(compute_type);
  power = power.to(compute_type);
  upstream = upstream.to(compute_type);

  auto grad_base =
      at::where(power == 0, 0, upstream * (power * at::pow(base, power - 1)));
  auto local_grad_power = at::where((base == 0) & (power >= 0), 0,
                                    at::pow(base, power) * at::log(base));
  auto grad_power = upstream * local_grad_power;
  base_grad.copy_(grad_base.sum_to_size(base_grad.sizes()));
  exponent_grad.copy_(grad_power.sum_to_size(exponent_grad.sizes()));
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(PowBackward, 1)

}  // namespace infini::ops
