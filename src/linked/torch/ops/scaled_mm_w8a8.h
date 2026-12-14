#ifndef INFINI_OPS_LINKED_TORCH_OPS_SCALED_MM_W8A8_H_
#define INFINI_OPS_LINKED_TORCH_OPS_SCALED_MM_W8A8_H_

#include <optional>
#include <utility>

#include "base/scaled_mm_w8a8.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchScaledMmW8a8 : public ::infini::ops::ScaledMmW8a8 {
 public:
  using ::infini::ops::ScaledMmW8a8::ScaledMmW8a8;
  using ::infini::ops::ScaledMmW8a8::operator();

  void operator()(const Tensor a, const Tensor b, const Tensor a_scales,
                  const Tensor b_scales, std::optional<Tensor> bias,
                  const bool trans_weight, Tensor out) const override {
    ValidateCallMetadata(a, b, a_scales, b_scales, bias, out);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    Backend::Call(ToAten(out, out_metadata_), ToAten(a, a_metadata_),
                  ToAten(b, b_metadata_), ToAten(a_scales, a_scales_metadata_),
                  ToAten(b_scales, b_scales_metadata_),
                  ToOptionalAten(bias, bias_metadata_), trans_weight);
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
