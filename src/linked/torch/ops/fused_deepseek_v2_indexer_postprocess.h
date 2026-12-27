#ifndef INFINI_OPS_LINKED_TORCH_OPS_FUSED_DEEPSEEK_V2_INDEXER_POSTPROCESS_H_
#define INFINI_OPS_LINKED_TORCH_OPS_FUSED_DEEPSEEK_V2_INDEXER_POSTPROCESS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "base/fused_deepseek_v2_indexer_postprocess.h"
#include "torch/tensor_.h"

namespace infini::ops::linked::torch {

template <typename Backend>
class TorchFusedDeepseekV2IndexerPostprocess
    : public ::infini::ops::FusedDeepseekV2IndexerPostprocess {
 public:
  using ::infini::ops::FusedDeepseekV2IndexerPostprocess::
      FusedDeepseekV2IndexerPostprocess;
  using ::infini::ops::FusedDeepseekV2IndexerPostprocess::operator();
  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor kw, const Tensor norm_weight,
                  const Tensor norm_bias, const Tensor positions,
                  const Tensor cos_sin_cache, const int64_t num_cache_tokens,
                  const bool is_neox, const double eps,
                  const double weights_scale, const Tensor slot_mapping,
                  Tensor q_out, Tensor k_out, Tensor weights_out,
                  Tensor kv_cache) const override {
    ValidateCallMetadata(q, kw, norm_weight, norm_bias, positions,
                         cos_sin_cache, num_cache_tokens, is_neox, eps,
                         weights_scale, slot_mapping, q_out, k_out, weights_out,
                         kv_cache);
    const typename Backend::StreamGuard stream_guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto at_q = ToAten(q, q_metadata_);
    auto at_kw = ToAten(kw, kw_metadata_);
    auto at_norm_weight = ToAten(norm_weight, norm_weight_metadata_);
    auto at_norm_bias = ToAten(norm_bias, norm_bias_metadata_);
    auto at_positions = ToAten(positions, positions_metadata_);
    auto at_cos_sin_cache = ToAten(cos_sin_cache, cos_sin_cache_metadata_);
    auto at_slot_mapping = ToAten(slot_mapping, slot_mapping_metadata_);
    auto at_q_out = ToAten(q_out, q_out_metadata_);
    auto at_k_out = ToAten(k_out, k_out_metadata_);
    auto at_weights_out = ToAten(weights_out, weights_out_metadata_);
    auto at_kv_cache = ToAten(kv_cache, kv_cache_metadata_);
    Backend::Call(std::move(at_q), std::move(at_kw), std::move(at_norm_weight),
                  std::move(at_norm_bias), std::move(at_positions),
                  std::move(at_cos_sin_cache), num_cache_tokens, is_neox, eps,
                  weights_scale, std::move(at_slot_mapping),
                  std::move(at_q_out), std::move(at_k_out),
                  std::move(at_weights_out), std::move(at_kv_cache));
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
