#include "torch/ops/repeat_interleave_backward/repeat_interleave_backward.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
Operator<RepeatInterleaveBackward, kDev, 1>::Operator(const Tensor grad_output,
                                                      const int64_t dim,
                                                      Tensor grad_input)
    : RepeatInterleaveBackward{grad_output, dim, grad_input} {}

template <Device::Type kDev>
Operator<RepeatInterleaveBackward, kDev, 1>::Operator(
    const Tensor grad_output, const int64_t repeats,
    const std::optional<int64_t> dim, Tensor grad_input)
    : RepeatInterleaveBackward{grad_output, repeats, dim, grad_input} {}

template <Device::Type kDev>
Operator<RepeatInterleaveBackward, kDev, 1>::Operator(
    const Tensor grad_output, const Tensor repeats,
    const std::optional<int64_t> dim, Tensor grad_input)
    : RepeatInterleaveBackward{grad_output, repeats, dim, grad_input} {}

template <Device::Type kDev>
void Operator<RepeatInterleaveBackward, kDev, 1>::operator()(
    const Tensor grad_output, const int64_t dim, Tensor grad_input) const {
  const auto count = input_size_;
  (*this)(grad_output, count == 0 ? 0 : output_size_ / count, dim, grad_input);
}

template <Device::Type kDev>
void Operator<RepeatInterleaveBackward, kDev, 1>::operator()(
    const Tensor grad_output, const int64_t repeats,
    const std::optional<int64_t> dim, Tensor grad_input) const {
  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto at_grad_output = ToAtenTensor<kDev>(
      const_cast<void*>(grad_output.data()), grad_output_shape_,
      grad_output_strides_, grad_output_type_, device_index_);
  auto at_grad_input =
      ToAtenTensor<kDev>(grad_input.data(), grad_input_shape_,
                         grad_input_strides_, grad_input_type_, device_index_);
  if (at_grad_input.numel() == 0) return;
  if (repeats == 0) {
    at_grad_input.zero_();
    return;
  }

  const auto axis = dim_.value_or(0);
  auto sizes = at_grad_output.sizes().vec();
  sizes[axis] = input_size_;
  sizes.insert(sizes.begin() + axis + 1, repeats);
  auto result = at_grad_output.reshape(sizes).sum(axis + 1);
  at_grad_input.copy_(result.reshape(at_grad_input.sizes()));
}

template <Device::Type kDev>
void Operator<RepeatInterleaveBackward, kDev, 1>::operator()(
    const Tensor grad_output, const Tensor repeats,
    const std::optional<int64_t> dim, Tensor grad_input) const {
  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto at_grad_output = ToAtenTensor<kDev>(
      const_cast<void*>(grad_output.data()), grad_output_shape_,
      grad_output_strides_, grad_output_type_, device_index_);
  auto at_grad_input =
      ToAtenTensor<kDev>(grad_input.data(), grad_input_shape_,
                         grad_input_strides_, grad_input_type_, device_index_);
  auto at_repeats =
      ToAtenTensor<kDev>(const_cast<void*>(repeats.data()), repeats_shape_,
                         repeats_strides_, repeats_type_, device_index_)
          .reshape({-1});
  if (at_repeats.numel() == 1) {
    at_repeats = at_repeats.expand({input_size_});
  }
  auto indices =
      at::repeat_interleave(at_repeats, c10::optional<int64_t>{output_size_});
  auto result = at::zeros(at_grad_input.sizes(), at_grad_input.options());
  if (dim_) {
    result.index_add_(*dim_, indices, at_grad_output);
  } else {
    result.reshape({-1}).index_add_(0, indices, at_grad_output);
  }
  at_grad_input.copy_(result);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(RepeatInterleaveBackward, 1)

}  // namespace infini::ops
