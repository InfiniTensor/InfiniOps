#ifndef INFINI_OPS_LINKED_TORCH_OPS_TOPK_INDICES_CONTEXT_LENS_H_
#define INFINI_OPS_LINKED_TORCH_OPS_TOPK_INDICES_CONTEXT_LENS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/topk_indices_context_lens.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchTopkIndicesContextLens
    : public ::infini::ops::TopkIndicesContextLens {
 public:
  using ::infini::ops::TopkIndicesContextLens::TopkIndicesContextLens;
  using ::infini::ops::TopkIndicesContextLens::operator();

  void operator()(const Tensor indices, Tensor topk_lens) const override {
    ValidateCallMetadata(indices, topk_lens);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_indices = ToAten(indices, indices_metadata_);
    auto at_topk_lens = ToAten(topk_lens, topk_lens_metadata_);
    Backend::Call(std::move(at_indices), std::move(at_topk_lens));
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
