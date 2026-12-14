#ifndef INFINI_OPS_LINKED_TORCH_OPS_SILU_AND_MUL_QUANT_H_
#define INFINI_OPS_LINKED_TORCH_OPS_SILU_AND_MUL_QUANT_H_

#include <cstdint>
#include <optional>
#include <utility>

#include "base/silu_and_mul_quant.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchSiluAndMulQuant : public ::infini::ops::SiluAndMulQuant {
 public:
  using ::infini::ops::SiluAndMulQuant::SiluAndMulQuant;
  using ::infini::ops::SiluAndMulQuant::operator();

  void operator()(const Tensor input, const int64_t format, Tensor out,
                  std::optional<Tensor> out_scale) const override {
    ValidateCallMetadata(input, out, out_scale);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    Backend::Call(ToAten(out, out_metadata_),
                  ToOptionalAten(out_scale, out_scale_metadata_),
                  ToAten(input, input_metadata_), format);
  }

 private:
  at::Tensor ToAten(const Tensor tensor, const Tensor metadata) const {
    return ToAtenTensor<Backend::kDeviceType>(
        const_cast<void*>(tensor.data()), metadata.shape(), metadata.strides(),
        metadata.dtype(), device_index_);
  }

  std::optional<at::Tensor> ToOptionalAten(
      const std::optional<Tensor>& tensor,
      const std::optional<Tensor>& metadata) const {
    if (!tensor) return std::nullopt;
    return ToAten(*tensor, *metadata);
  }
};

}  // namespace infini::ops::linked::torch

#endif
