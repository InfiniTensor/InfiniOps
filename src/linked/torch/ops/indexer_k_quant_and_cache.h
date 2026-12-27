#ifndef INFINI_OPS_LINKED_TORCH_OPS_INDEXER_K_QUANT_AND_CACHE_H_
#define INFINI_OPS_LINKED_TORCH_OPS_INDEXER_K_QUANT_AND_CACHE_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/indexer_k_quant_and_cache.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchIndexerKQuantAndCache : public ::infini::ops::IndexerKQuantAndCache {
 public:
  using ::infini::ops::IndexerKQuantAndCache::IndexerKQuantAndCache;
  using ::infini::ops::IndexerKQuantAndCache::operator();

  void operator()(const Tensor k, Tensor kv_cache, const Tensor slot_mapping,
                  const int64_t quant_block_size,
                  const std::string scale_fmt) const override {
    ValidateCallMetadata(k, kv_cache, slot_mapping, quant_block_size,
                         scale_fmt);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_k = ToAten(k, k_metadata_);
    auto at_kv_cache = ToAten(kv_cache, kv_cache_metadata_);
    auto at_slot_mapping = ToAten(slot_mapping, slot_mapping_metadata_);
    Backend::Call(std::move(at_k), std::move(at_kv_cache),
                  std::move(at_slot_mapping), quant_block_size, scale_fmt);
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
