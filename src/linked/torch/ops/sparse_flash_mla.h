#ifndef INFINI_OPS_LINKED_TORCH_OPS_SPARSE_FLASH_MLA_H_
#define INFINI_OPS_LINKED_TORCH_OPS_SPARSE_FLASH_MLA_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/sparse_flash_mla.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchSparseFlashMla : public ::infini::ops::SparseFlashMla {
 public:
  using ::infini::ops::SparseFlashMla::SparseFlashMla;
  using ::infini::ops::SparseFlashMla::operator();
  bool capture_safe() const override { return true; }

  void operator()(const Tensor query, const Tensor kv_cache,
                  const Tensor indices, const Tensor topk_lens,
                  const double scale, std::optional<Tensor> attn_sink,
                  Tensor output) const override {
    ValidateCallMetadata(query, kv_cache, indices, topk_lens, scale, attn_sink,
                         output);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_query = ToAten(query, query_metadata_);
    auto at_kv_cache = ToAten(kv_cache, kv_cache_metadata_);
    auto at_indices = ToAten(indices, indices_metadata_);
    auto at_topk_lens = ToAten(topk_lens, topk_lens_metadata_);
    auto at_attn_sink = ToOptionalAten(attn_sink, attn_sink_metadata_);
    auto at_output = ToAten(output, output_metadata_);
    Backend::Call(std::move(at_query), std::move(at_kv_cache),
                  std::move(at_indices), std::move(at_topk_lens), scale,
                  std::move(at_attn_sink), std::move(at_output));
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
