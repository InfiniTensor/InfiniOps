#ifndef INFINI_OPS_LINKED_TORCH_OPS_COMPUTE_BLOCK_SPARSE_MQA_LOGITS_H_
#define INFINI_OPS_LINKED_TORCH_OPS_COMPUTE_BLOCK_SPARSE_MQA_LOGITS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/compute_block_sparse_mqa_logits.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchComputeBlockSparseMqaLogits
    : public ::infini::ops::ComputeBlockSparseMqaLogits {
 public:
  using ::infini::ops::ComputeBlockSparseMqaLogits::ComputeBlockSparseMqaLogits;
  using ::infini::ops::ComputeBlockSparseMqaLogits::operator();
  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor kv_cache,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_kv,
                  const Tensor block_table, const Tensor weights,
                  const int64_t max_q_len, const int64_t max_kv_len,
                  const int64_t max_context_len, Tensor logits) const override {
    ValidateCallMetadata(q, kv_cache, cu_seqlens_q, cu_seqlens_kv, block_table,
                         weights, max_q_len, max_kv_len, max_context_len,
                         logits);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_q = ToAten(q, q_metadata_);
    auto at_kv_cache = ToAten(kv_cache, kv_cache_metadata_);
    auto at_cu_seqlens_q = ToAten(cu_seqlens_q, cu_seqlens_q_metadata_);
    auto at_cu_seqlens_kv = ToAten(cu_seqlens_kv, cu_seqlens_kv_metadata_);
    auto at_block_table = ToAten(block_table, block_table_metadata_);
    auto at_weights = ToAten(weights, weights_metadata_);
    auto at_logits = ToAten(logits, logits_metadata_);
    Backend::Call(std::move(at_q), std::move(at_kv_cache),
                  std::move(at_cu_seqlens_q), std::move(at_cu_seqlens_kv),
                  std::move(at_block_table), std::move(at_weights), max_q_len,
                  max_kv_len, max_context_len, std::move(at_logits));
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
