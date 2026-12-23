#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_OPS_FLASH_ATTN_WITH_KVCACHE_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_OPS_FLASH_ATTN_WITH_KVCACHE_MATE_H_

#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "base/flash_attn_with_kvcache.h"
#include "capture_handle.h"

namespace infini::ops {

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMoore, 16>
    : public FlashAttnWithKvcache, public CapturePreparation {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;
  using FlashAttnWithKvcache::operator();
  ~Operator() override;
  bool capture_safe() const override;
  bool PrepareCapture(const HostInputLookup&) override;

  // Only read-only, single-token decode is eligible for capture.
  Operator(const Config& config, const Tensor q, Tensor k_cache, Tensor v_cache,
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
           const std::optional<Tensor> softmax_lse)
      : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse) {
    if (q_shape_.size() != 4 || q_shape_[1] != 1 ||
        cache_seqlens_shape_.empty() || has_k_ || has_v_)
      return;
    for (const auto* arg :
         {&k, &v, &rotary_cos, &rotary_sin, &cache_seqlens, &cache_batch_idx,
          &cache_leftpad, &block_table, &alibi_slopes, &softmax_lse}) {
      if (*arg && !(*arg)->data() && (*arg)->numel()) return;
    }
    // The cache key owns only metadata. Never keep borrowed tensor addresses.
    auto key = detail::CacheKey::Build(
        FlashAttnWithKvcacheConfig::BoundFrom(config), q, k_cache, v_cache, k,
        v, rotary_cos, rotary_sin, cache_seqlens, cache_batch_idx,
        cache_leftpad, block_table, alibi_slopes, softmax_scale, causal,
        window_size, softcap, rotary_interleaved, num_splits,
        return_softmax_lse, out, softmax_lse);
    for (auto& view : key.tensors) {
      if (!view.data() && view.numel()) return;
      view.data() = nullptr;
    }
    key_ = std::make_shared<const detail::CacheKey>(std::move(key));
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

 private:
  struct MateState;

  void Run(const Tensor q, Tensor k_cache, Tensor v_cache,
           const std::optional<Tensor> k, const std::optional<Tensor> v,
           const std::optional<Tensor> rotary_cos,
           const std::optional<Tensor> rotary_sin,
           const std::optional<Tensor> cache_seqlens,
           const std::optional<int64_t> scalar_cache_seqlens,
           const std::optional<Tensor> cache_batch_idx,
           const std::optional<Tensor> cache_leftpad,
           const std::optional<Tensor> block_table,
           const std::optional<Tensor> alibi_slopes,
           const std::optional<double> softmax_scale, const bool causal,
           const std::vector<int64_t> window_size, const double softcap,
           const bool rotary_interleaved, const int64_t num_splits,
           const bool return_softmax_lse, Tensor out,
           std::optional<Tensor> softmax_lse) const;

  std::shared_ptr<const detail::CacheKey> key_;
  bool prepared_ = false;
  mutable std::mutex runtime_mutex_;
  mutable std::shared_ptr<MateState> state_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TVM_FFI_MOORE_OPS_FLASH_ATTN_WITH_KVCACHE_MATE_H_
