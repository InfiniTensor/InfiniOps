#include "torch/ops/narrow_copy/narrow_copy.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
void Operator<NarrowCopy, kDev, 8>::operator()(const Tensor input,
                                               const int64_t dim,
                                               const int64_t start,
                                               const int64_t length,
                                               Tensor out) const {
  const auto device_index = out.device().index();
  const TorchStreamGuard<kDev> stream_guard{stream_, device_index};
  auto at_self =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, input_type_, device_index);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index);

  if (!at_self.device().is_cpu()) {
    const auto slice = at_self.narrow(dim, start, length);
    TORCH_CHECK(at_out.sizes().equals(slice.sizes()),
                "narrow_copy: output shape mismatch");
    at_out.copy_(slice);
    return;
  }
  at::narrow_copy_out(at_out, at_self, dim, start, length);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(NarrowCopy, 8)

}  // namespace infini::ops
