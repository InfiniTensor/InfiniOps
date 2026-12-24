#include "torch/ops/slow_conv3d_forward/slow_conv3d_forward.h"

#include "torch/instantiate.h"
#include "torch/ops/slow_conv3d/conv3d.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
void Operator<SlowConv3dForward, kDev, 8>::operator()(
    const Tensor input, const Tensor weight, const std::optional<Tensor> bias,
    const std::vector<int64_t> kernel_size, const std::vector<int64_t> stride,
    const std::vector<int64_t> padding, Tensor output) const {
  const auto device_index = output.device().index();
  const TorchStreamGuard<kDev> stream_guard{stream_, device_index};
  auto at_self =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, input_type_, device_index);
  auto at_weight =
      ToAtenTensor<kDev>(const_cast<void*>(weight.data()), weight_shape_,
                         weight_strides_, weight_type_, device_index);
  auto at_output =
      ToAtenTensor<kDev>(output.data(), output_shape_, output_strides_,
                         output_type_, device_index);
  c10::optional<at::Tensor> at_bias;
  if (bias.has_value()) {
    at_bias = c10::optional<at::Tensor>{
        ToAtenTensor<kDev>(const_cast<void*>(bias->data()), bias->shape(),
                           bias->strides(), bias->dtype(), device_index)};
  }

  if (!at_self.device().is_cpu()) {
    detail::CopyConv3dResult(at_self, at_weight, at_bias, kernel_size, stride,
                             padding, at_output);
    return;
  }
  at::slow_conv3d_forward_out(at_output, at_self, at_weight, kernel_size,
                              at_bias, stride, padding);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(SlowConv3dForward, 8)

}  // namespace infini::ops
