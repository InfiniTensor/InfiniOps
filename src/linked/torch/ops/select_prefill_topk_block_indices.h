#ifndef INFINI_OPS_LINKED_TORCH_OPS_SELECT_PREFILL_TOPK_BLOCK_INDICES_H_
#define INFINI_OPS_LINKED_TORCH_OPS_SELECT_PREFILL_TOPK_BLOCK_INDICES_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/select_prefill_topk_block_indices.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchSelectPrefillTopkBlockIndices
    : public ::infini::ops::SelectPrefillTopkBlockIndices {
 public:
  using ::infini::ops::SelectPrefillTopkBlockIndices::
      SelectPrefillTopkBlockIndices;
  using ::infini::ops::SelectPrefillTopkBlockIndices::operator();

  void operator()(const Tensor logits, const Tensor cu_seqlen_ks,
                  const Tensor cu_seqlen_ke,
                  Tensor topk_indices) const override {
    ValidateCallMetadata(logits, cu_seqlen_ks, cu_seqlen_ke, topk_indices);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_logits = ToAten(logits, logits_metadata_);
    auto at_cu_seqlen_ks = ToAten(cu_seqlen_ks, cu_seqlen_ks_metadata_);
    auto at_cu_seqlen_ke = ToAten(cu_seqlen_ke, cu_seqlen_ke_metadata_);
    auto at_topk_indices = ToAten(topk_indices, topk_indices_metadata_);
    Backend::Call(std::move(at_logits), std::move(at_cu_seqlen_ks),
                  std::move(at_cu_seqlen_ke), std::move(at_topk_indices));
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
