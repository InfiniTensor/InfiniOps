#include "torch/ops/internal_stack/internal_stack.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
void Operator<internal::Stack, kDev, 8>::operator()(
    const std::vector<Tensor> tensors, const int64_t dim, Tensor out) const {
  const auto device_index = out.device().index();
  const TorchStreamGuard<kDev> stream_guard{stream_, device_index};
  std::vector<at::Tensor> at_tensors;
  at_tensors.reserve(tensors.size());
  for (const auto& tensor : tensors) {
    at_tensors.push_back(ToAtenTensor<kDev>(const_cast<void*>(tensor.data()),
                                            tensor.shape(), tensor.strides(),
                                            tensor.dtype(), device_index));
  }
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index);

  // Preserve the functional stack layout for negative axes.
  at::stack_out(at_out, at_tensors, dim);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(internal::Stack, 8)

}  // namespace infini::ops
