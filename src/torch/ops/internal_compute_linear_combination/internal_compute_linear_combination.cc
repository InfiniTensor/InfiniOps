#include "torch/ops/internal_compute_linear_combination/internal_compute_linear_combination.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
void Operator<internal::ComputeLinearCombination, kDev, 8>::operator()(
    const Tensor input, const Tensor coefficients, Tensor out) const {
  const auto device_index = out.device().index();
  const TorchStreamGuard<kDev> stream_guard{stream_, device_index};
  auto at_input =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, input_type_, device_index);
  auto at_coefficients = ToAtenTensor<kDev>(
      const_cast<void*>(coefficients.data()), coefficients_shape_,
      coefficients_strides_, coefficients_type_, device_index);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index);

  // The ATen kernel accumulates into its destination.
  at_out.zero_();
  at::_compute_linear_combination_out(at_out, at_input, at_coefficients);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(internal::ComputeLinearCombination, 8)

}  // namespace infini::ops
