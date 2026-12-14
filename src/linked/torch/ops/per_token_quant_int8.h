#ifndef INFINI_OPS_LINKED_TORCH_OPS_PER_TOKEN_QUANT_INT8_H_
#define INFINI_OPS_LINKED_TORCH_OPS_PER_TOKEN_QUANT_INT8_H_

#include <utility>

#include "base/per_token_quant_int8.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchPerTokenQuantInt8 : public ::infini::ops::PerTokenQuantInt8 {
 public:
  using ::infini::ops::PerTokenQuantInt8::PerTokenQuantInt8;
  using ::infini::ops::PerTokenQuantInt8::operator();

  void operator()(const Tensor input, Tensor out, Tensor scale) const override {
    ValidateCallMetadata(input, out, scale);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    Backend::Call(ToAten(out, out_metadata_), ToAten(scale, scale_metadata_),
                  ToAten(input, input_metadata_));
  }

 private:
  at::Tensor ToAten(const Tensor tensor, const Tensor metadata) const {
    return ToAtenTensor<Backend::kDeviceType>(
        const_cast<void*>(tensor.data()), metadata.shape(), metadata.strides(),
        metadata.dtype(), device_index_);
  }
};

}  // namespace infini::ops::linked::torch

#endif
