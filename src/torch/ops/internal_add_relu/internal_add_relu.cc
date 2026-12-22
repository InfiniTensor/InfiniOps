#include "torch/ops/internal_add_relu/internal_add_relu.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
void Operator<internal::AddRelu, kDev, 8>::operator()(const Tensor input,
                                                      const Tensor other,
                                                      const double alpha,
                                                      Tensor out) const {
  const auto device_index = out.device().index();
  const TorchStreamGuard<kDev> stream_guard{stream_, device_index};
  auto at_self =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, input_type_, device_index);
  auto at_other =
      ToAtenTensor<kDev>(const_cast<void*>(other.data()), other_shape_,
                         other_strides_, other_type_, device_index);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index);

  if (!at_self.device().is_cpu()) {
    at::add_out(at_out, at_self, at_other, alpha);
    at_out.relu_();
    return;
  }
  at::_add_relu_out(at_out, at_self, at_other, alpha);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(internal::AddRelu, 8)

}  // namespace infini::ops
