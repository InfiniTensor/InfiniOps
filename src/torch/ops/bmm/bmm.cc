#include "torch/ops/bmm/bmm.h"

#include "torch/instantiate.h"
#include "torch/stream_guard.h"
#include "torch/tensor_.h"

namespace infini::ops {

template <Device::Type kDev>
void Operator<Bmm, kDev, 16>::operator()(const Tensor input, const Tensor mat2,
                                         Tensor out) const {
  const TorchStreamGuard<kDev> guard{stream_, device_index_};
  auto at_input =
      ToAtenTensor<kDev>(const_cast<void*>(input.data()), input_shape_,
                         input_strides_, input_type_, device_index_);
  auto at_mat2 = ToAtenTensor<kDev>(const_cast<void*>(mat2.data()), mat2_shape_,
                                    mat2_strides_, mat2_type_, device_index_);
  auto at_out = ToAtenTensor<kDev>(out.data(), out_shape_, out_strides_,
                                   out_type_, device_index_);

  at::bmm_out(at_out, at_input, at_mat2);
}

INFINI_OPS_INSTANTIATE_TORCH_OPERATOR(Bmm, 16)

}  // namespace infini::ops
