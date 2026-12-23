#ifndef INFINI_OPS_LINKED_TORCH_OPS_CONCAT_AND_CACHE_MLA_H_
#define INFINI_OPS_LINKED_TORCH_OPS_CONCAT_AND_CACHE_MLA_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/concat_and_cache_mla.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchConcatAndCacheMla : public ::infini::ops::ConcatAndCacheMla {
 public:
  using ::infini::ops::ConcatAndCacheMla::ConcatAndCacheMla;
  using ::infini::ops::ConcatAndCacheMla::operator();

  void operator()(const Tensor kv_c, const Tensor k_pe, Tensor kv_cache,
                  const Tensor slot_mapping, const std::string kv_cache_dtype,
                  const Tensor scale) const override {
    ValidateCallMetadata(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype,
                         scale);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_kv_c = ToAten(kv_c, kv_c_metadata_);
    auto at_k_pe = ToAten(k_pe, k_pe_metadata_);
    auto at_kv_cache = ToAten(kv_cache, kv_cache_metadata_);
    auto at_slot_mapping = ToAten(slot_mapping, slot_mapping_metadata_);
    auto at_scale = ToAten(scale, scale_metadata_);
    Backend::Call(std::move(at_kv_c), std::move(at_k_pe),
                  std::move(at_kv_cache), std::move(at_slot_mapping),
                  kv_cache_dtype, std::move(at_scale));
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
