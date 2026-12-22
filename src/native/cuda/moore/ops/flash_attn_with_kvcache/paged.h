#ifndef INFINI_OPS_MOORE_FLASH_ATTN_WITH_KVCACHE_PAGED_H_
#define INFINI_OPS_MOORE_FLASH_ATTN_WITH_KVCACHE_PAGED_H_

#include "base/flash_attn_with_kvcache.h"

namespace infini::ops {

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMoore, 8>
    : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;
  using FlashAttnWithKvcache::operator();
  size_t workspace_size_in_bytes() const override {
    return head_size_ == 128 ? q_shape_[0] * q_shape_[2] * (128 + 2) *
                                   SplitCount() * sizeof(float)
                             : 0;
  }

  int SplitCount() const {
    return q_shape_[2] == 8 && q_dtype_ == DataType::kBFloat16 &&
                   k_cache_shape_[1] == 256 && k_cache_shape_[2] == 1 &&
                   block_table_shape_[1] <= 32
               ? 128
               : 64;
  }

  bool capture_safe() const override { return true; }

  template <typename... Args>
  static bool supports(const Config& cfg, const Args&... args) {
    if (!supports(args...)) return false;
    if (!cfg.requires_config_aware_provider()) return true;
    if constexpr (sizeof...(Args) == 21) {
      const auto views = std::tie(args...);
      const auto& q = std::get<0>(views);
      const auto& kc = std::get<1>(views);
      const auto& vc = std::get<2>(views);
      const auto& blocks = std::get<10>(views);
      return dynamic_cast<const internal::PackedKvReadConfig*>(&cfg) &&
             cfg.implementation_index() == 8 &&
             kc.dtype() == DataType::kBFloat16 && kc.size(0) > 1 &&
             kc.size(0) <= 1025 && kc.size(1) == 256 && kc.size(2) == 8 &&
             kc.size(3) == 128 && q.size(2) == 8 && kc.IsContiguous() &&
             vc.IsContiguous() && blocks && blocks->size(1) <= 32 &&
             !std::get<11>(views);
    }
    return false;
  }
  // This kernel reads an existing page table and never appends K/V.
  static bool supports(Tensor, Tensor, Tensor, Tensor) { return false; }

  template <typename Lengths>
  static bool supports(
      Tensor q, Tensor k_cache, Tensor v_cache, std::optional<Tensor> k,
      std::optional<Tensor> v, std::optional<Tensor> rotary_cos,
      std::optional<Tensor> rotary_sin, Lengths cache_seqlens,
      std::optional<Tensor> cache_batch_idx,
      std::optional<Tensor> cache_leftpad, std::optional<Tensor> block_table,
      std::optional<Tensor> alibi_slopes, std::optional<double> softmax_scale,
      bool causal, const std::vector<int64_t>& window_size, double softcap,
      bool rotary_interleaved, int64_t num_splits, bool return_softmax_lse,
      Tensor out, std::optional<Tensor> softmax_lse) {
    if constexpr (std::is_convertible_v<Lengths, int64_t>) {
      return false;
    } else {
      return FlashAttnWithKvcache::supports(
                 q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                 cache_seqlens, cache_batch_idx, cache_leftpad, block_table,
                 alibi_slopes, softmax_scale, causal, window_size, softcap,
                 rotary_interleaved, num_splits, return_softmax_lse, out,
                 softmax_lse) &&
             std::optional<Tensor>{cache_seqlens}.has_value() && block_table &&
             q.size(1) == 1 && (q.size(3) == 64 || q.size(3) == 128) && !k &&
             !rotary_cos && !cache_batch_idx && !cache_leftpad &&
             (!alibi_slopes || alibi_slopes->ndim() == 1) && causal &&
             window_size[0] == -1 && window_size[1] == -1 && softcap == 0.0 &&
             num_splits == 0 && !return_softmax_lse;
    }
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const int64_t cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override;

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const std::optional<Tensor> cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MOORE_FLASH_ATTN_WITH_KVCACHE_PAGED_H_
