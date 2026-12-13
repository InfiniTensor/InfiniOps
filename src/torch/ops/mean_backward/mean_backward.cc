#include "torch/ops/mean_backward/mean_backward.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
Operator<MeanBackward, kDev, 1>::Operator(const Tensor grad_output,
                                          const int64_t dim, const bool keepdim,
                                          Tensor grad_input)
    : MeanBackward{grad_output, dim, keepdim, grad_input} {}

template <Device::Type kDev>
Operator<MeanBackward, kDev, 1>::Operator(
    const Tensor grad_output, const std::optional<std::vector<int64_t>> dim,
    const bool keepdim, Tensor grad_input)
    : MeanBackward{grad_output, dim, keepdim, grad_input} {}

template <Device::Type kDev>
void Operator<MeanBackward, kDev, 1>::operator()(const Tensor grad_output,
                                                 const int64_t dim,
                                                 const bool keepdim,
                                                 Tensor grad_input) const {
  (*this)(grad_output, std::vector<int64_t>{dim}, keepdim, grad_input);
}

template <Device::Type kDev>
void Operator<MeanBackward, kDev, 1>::operator()(
    const Tensor grad_output, const std::optional<std::vector<int64_t>> dim,
    const bool keepdim, Tensor grad_input) const {
  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto at_grad_output = ToAtenTensor<kDev>(
      const_cast<void*>(grad_output.data()), grad_output_shape_,
      grad_output_strides_, grad_output_type_, device_index_);
  auto at_grad_input =
      ToAtenTensor<kDev>(grad_input.data(), grad_input_shape_,
                         grad_input_strides_, grad_input_type_, device_index_);

  if (at_grad_input.numel() == 0) {
    return;
  }

  auto expanded = at_grad_output.reshape(expanded_shape_);
  at_grad_input.copy_(expanded.expand(at_grad_input.sizes()) / count_);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(MeanBackward, 1)

}  // namespace infini::ops
