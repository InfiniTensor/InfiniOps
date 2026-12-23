#ifndef INFINI_OPS_LINKED_TORCH_OPS_MOE_SUM_WEIGHTED_H_
#define INFINI_OPS_LINKED_TORCH_OPS_MOE_SUM_WEIGHTED_H_

#include <optional>
#include <utility>

#include "base/moe_sum_weighted.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchMoeSumWeighted : public ::infini::ops::MoeSumWeighted {
 public:
  using ::infini::ops::MoeSumWeighted::MoeSumWeighted;
  using ::infini::ops::MoeSumWeighted::operator();

  void operator()(const Tensor input, std::optional<Tensor> topk_weights,
                  std::optional<Tensor> residual, const double routed_scale,
                  const double residual_scale, Tensor out) const override {
    ValidateCallMetadata(input, topk_weights, residual, routed_scale,
                         residual_scale, out);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    Backend::Call(ToAten(out, out_metadata_), ToAten(input, input_metadata_),
                  ToOptionalAten(topk_weights, topk_weights_metadata_),
                  ToOptionalAten(residual, residual_metadata_), routed_scale,
                  residual_scale);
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
