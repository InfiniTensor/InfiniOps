#ifndef INFINI_OPS_LINKED_TORCH_OPS_W8A8_GROUP_GEMM_H_
#define INFINI_OPS_LINKED_TORCH_OPS_W8A8_GROUP_GEMM_H_

#include <cstdint>
#include <optional>
#include <utility>

#include "base/w8a8_group_gemm.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchW8a8GroupGemm : public ::infini::ops::W8a8GroupGemm {
 public:
  using ::infini::ops::W8a8GroupGemm::W8a8GroupGemm;
  using ::infini::ops::W8a8GroupGemm::operator();

  void operator()(const Tensor input, const Tensor weight,
                  const Tensor input_scale, const Tensor weight_scale,
                  const Tensor tokens_per_experts,
                  std::optional<Tensor> sorted_token_ids,
                  std::optional<Tensor> bias, const bool trans_weight,
                  const bool is_decode, Tensor out) const override {
    ValidateCallMetadata(input, weight, input_scale, weight_scale,
                         tokens_per_experts, sorted_token_ids, bias, out);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    Backend::Call(ToAten(out, out_metadata_), ToAten(input, input_metadata_),
                  ToAten(weight, weight_metadata_),
                  ToAten(input_scale, input_scale_metadata_),
                  ToAten(weight_scale, weight_scale_metadata_),
                  ToAten(tokens_per_experts, tokens_per_experts_metadata_),
                  ToOptionalAten(sorted_token_ids, sorted_token_ids_metadata_),
                  ToOptionalAten(bias, bias_metadata_), trans_weight,
                  is_decode);
  }

 private:
  at::Tensor ToAten(const Tensor tensor, const Tensor metadata) const {
    // Host tensors (e.g. prefill `tokens_per_experts` / `sorted_token_ids`)
    // must stay CPU at::Tensors; wrapping them as device tensors would make the
    // provider read host memory through a device pointer.
    if (tensor.device().type() == Device::Type::kCpu) {
      return ToAtenTensor<Device::Type::kCpu>(
          const_cast<void*>(tensor.data()), metadata.shape(), metadata.strides(),
          metadata.dtype(), 0);
    }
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
