#ifndef INFINI_OPS_LINKED_TORCH_OPS_SELECT_DECODE_TOPK_BLOCK_INDICES_H_
#define INFINI_OPS_LINKED_TORCH_OPS_SELECT_DECODE_TOPK_BLOCK_INDICES_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/select_decode_topk_block_indices.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchSelectDecodeTopkBlockIndices
    : public ::infini::ops::SelectDecodeTopkBlockIndices {
 public:
  using ::infini::ops::SelectDecodeTopkBlockIndices::
      SelectDecodeTopkBlockIndices;
  using ::infini::ops::SelectDecodeTopkBlockIndices::operator();

  void operator()(const Tensor logits, const Tensor seq_lens,
                  Tensor topk_indices) const override {
    ValidateCallMetadata(logits, seq_lens, topk_indices);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_logits = ToAten(logits, logits_metadata_);
    auto at_seq_lens = ToAten(seq_lens, seq_lens_metadata_);
    auto at_topk_indices = ToAten(topk_indices, topk_indices_metadata_);
    Backend::Call(std::move(at_logits), std::move(at_seq_lens),
                  std::move(at_topk_indices));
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
