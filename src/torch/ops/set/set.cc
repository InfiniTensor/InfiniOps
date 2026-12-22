#include "torch/ops/set/set.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
void Operator<Set, kDev, 8>::operator()(Tensor /*input*/, const Tensor source,
                                        const int64_t storage_offset,
                                        const std::vector<int64_t> size,
                                        const std::vector<int64_t> stride,
                                        Tensor out) const {
  const auto device_index = out.device().index();
  const TorchStreamGuard<kDev> stream_guard{stream_, device_index};
  auto at_source =
      ToAtenTensor<kDev>(const_cast<void*>(source.data()), source_shape_,
                         source_strides_, source_type_, device_index);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index);

  // Rebinding a temporary tensor would leave the caller's output untouched.
  const auto selected = at_source.as_strided(size, stride, storage_offset);
  TORCH_CHECK(at_out.sizes().equals(selected.sizes()),
              "set: output shape must match source view");
  at_out.copy_(selected);
}

template <Device::Type kDev>
void Operator<Set, kDev, 8>::operator()(Tensor /*input*/, const Tensor source,
                                        Tensor out) const {
  const auto device_index = out.device().index();
  const TorchStreamGuard<kDev> stream_guard{stream_, device_index};
  auto at_source =
      ToAtenTensor<kDev>(const_cast<void*>(source.data()), source_shape_,
                         source_strides_, source_type_, device_index);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index);

  TORCH_CHECK(at_out.sizes().equals(at_source.sizes()),
              "set: output shape must match source view");
  at_out.copy_(at_source);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(Set, 8)

}  // namespace infini::ops
