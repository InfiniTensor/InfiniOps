#ifndef INFINI_OPS_MARS_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
#define INFINI_OPS_MARS_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_

#include <optional>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "native/cuda/mars/ops/flash_attn_common.h"

namespace infini::ops {

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMars, 0>
    : public FlashAttnWithKvcache {
 public:
  Operator(const Tensor q, Tensor k_cache, Tensor v_cache,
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
           std::optional<Tensor> softmax_lse)
      : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse) {
  }

  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const std::optional<Tensor> cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    using namespace mars_flash_attn;
    // unsqueeze(0) creates a singleton batch with zero stride.
    const auto packed = [](const Tensor& t) {
      return t.IsContiguous() ||
             (t.size(0) == 1 && t.stride(0) == 0 &&
              t.stride(3) == 1 && t.stride(2) == t.size(3) &&
              t.stride(1) == t.size(2) * t.size(3));
    };
    return FlashAttnWithKvcache::supports(
               q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               softmax_scale, causal, window_size, softcap, rotary_interleaved,
               num_splits, return_softmax_lse, out, softmax_lse) &&
           ((cache_seqlens && block_table && FitsDescriptor(*cache_seqlens) &&
             FitsDescriptor(*block_table)) ||
            (!cache_seqlens && !block_table && !causal &&
             window_size[0] == -1 && window_size[1] == -1 &&
             q.shape() == k_cache.shape() && q.size(3) == 72 &&
             q.dtype() == DataType::kBFloat16 && packed(q) &&
             packed(k_cache) && packed(v_cache) &&
             out.IsContiguous())) &&
           !k && !v && !rotary_cos &&
           !rotary_sin && !cache_batch_idx && !cache_leftpad && !alibi_slopes &&
           !return_softmax_lse && !softmax_lse && softcap == 0.0 &&
           num_splits <= 1 && k_cache.shape() == v_cache.shape() &&
           FitsDescriptor(q) && FitsDescriptor(k_cache) &&
           FitsDescriptor(v_cache) &&
           q.size(2) <= INT_MAX / q.size(1) && FitsDescriptor(out) &&
           ValidScale(softmax_scale) &&
           window_size[0] <= INT_MAX && window_size[1] <= INT_MAX;
  }

  // The short form has no page table.
  static bool supports(const Tensor, Tensor, Tensor, Tensor) { return false; }

  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const int64_t cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    return false;
  }

  std::size_t workspace_size_in_bytes() const override {
    if (q_shape_.size() < 3) return 0;
    return static_cast<std::size_t>(q_shape_[0]) *
           static_cast<std::size_t>(q_shape_[1]) *
           static_cast<std::size_t>(q_shape_[2]) * sizeof(float);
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

#endif  // INFINI_OPS_MARS_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
