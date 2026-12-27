#ifndef INFINI_OPS_LINKED_TORCH_OPS_PAGED_ATTENTION_MLA_H_
#define INFINI_OPS_LINKED_TORCH_OPS_PAGED_ATTENTION_MLA_H_

#include <cstdint>
#include <utility>

#include "base/paged_attention_mla.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchPagedAttentionMla : public ::infini::ops::PagedAttentionMla {
 public:
  using ::infini::ops::PagedAttentionMla::PagedAttentionMla;
  using ::infini::ops::PagedAttentionMla::operator();
  bool capture_safe() const override { return true; }

  void operator()(const Tensor output, const Tensor query,
                  const Tensor kv_cache, const double scale,
                  const Tensor block_tables, const Tensor context_lens,
                  const int64_t max_context_len,
                  const Tensor softmax_lse) const override {
    ValidateCallMetadata(output, query, kv_cache, scale, block_tables,
                         context_lens, max_context_len, softmax_lse);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_output = ToAten(output, output_metadata_);
    auto at_query = ToAten(query, query_metadata_);
    auto at_kv_cache = ToAten(kv_cache, kv_cache_metadata_);
    auto at_block_tables = ToAten(block_tables, block_tables_metadata_);
    auto at_context_lens = ToAten(context_lens, context_lens_metadata_);
    auto at_softmax_lse = ToAten(softmax_lse, softmax_lse_metadata_);
    Backend::Call(std::move(at_output), std::move(at_query),
                  std::move(at_kv_cache), scale, std::move(at_block_tables),
                  std::move(at_context_lens), max_context_len,
                  std::move(at_softmax_lse));
  }

 private:
  at::Tensor ToAten(const Tensor tensor, const Tensor metadata) const {
    return ToAtenTensor<Backend::kDeviceType>(
        const_cast<void*>(tensor.data()), metadata.shape(), metadata.strides(),
        metadata.dtype(), device_index_);
  }
};

}  // namespace infini::ops::linked::torch

#endif  // INFINI_OPS_LINKED_TORCH_OPS_PAGED_ATTENTION_MLA_H_
