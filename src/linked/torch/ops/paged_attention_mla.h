#ifndef INFINI_OPS_LINKED_TORCH_OPS_PAGED_ATTENTION_MLA_H_
#define INFINI_OPS_LINKED_TORCH_OPS_PAGED_ATTENTION_MLA_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/paged_attention_mla.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchPagedAttentionMla : public ::infini::ops::PagedAttentionMla {
 public:
  using ::infini::ops::PagedAttentionMla::PagedAttentionMla;
  using ::infini::ops::PagedAttentionMla::operator();

  void operator()(const Tensor query, const Tensor kv_cache, const double scale, const Tensor block_tables, const Tensor context_lens, const int64_t max_context_len, const bool use_cuda_graph, const Tensor softmax_lse, Tensor out) const override {
    ValidateCallMetadata(query, kv_cache, scale, block_tables, context_lens, max_context_len, use_cuda_graph, softmax_lse, out);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_query = ToAten(query, query_metadata_);
    auto at_kv_cache = ToAten(kv_cache, kv_cache_metadata_);
    auto at_block_tables = ToAten(block_tables, block_tables_metadata_);
    auto at_context_lens = ToAten(context_lens, context_lens_metadata_);
    auto at_softmax_lse = ToAten(softmax_lse, softmax_lse_metadata_);
    auto at_out = ToAten(out, out_metadata_);
    Backend::Call(std::move(at_query), std::move(at_kv_cache), scale, std::move(at_block_tables), std::move(at_context_lens), max_context_len, use_cuda_graph, std::move(at_softmax_lse), std::move(at_out));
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
