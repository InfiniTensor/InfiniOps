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
  bool capture_safe() const override { return true; }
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
    // Freeze the choice at preparation so replay always uses the same scratch.
    const char* opt = std::getenv("INFINIOPS_MARS_SPLIT_KV");
    if (opt && opt[0] == '1' && !opt[1] && num_splits == 0 &&
        q.dtype() == DataType::kBFloat16 && q.size(0) <= 16 &&
        (q.size(1) == 1 ||
         (q.size(1) == 4 && causal && k_cache.size(2) == 8)) &&
        q.size(2) == 8 && q.size(3) == 128 && k_cache.size(1) == 256 &&
        (k_cache.size(2) == 1 || k_cache.size(2) == q.size(2)) && block_table &&
        block_table->size(1) >= 16 && window_size[0] == -1 &&
        (window_size[1] == -1 || window_size[1] == 0)) {
      splits_ = 16;
      // X203 MHA decode: keep the number of independent head partitions
      // high for small batches, but avoid excess partials at larger batches.
      // Leave grouped attention and multi-query verification unchanged.
      if (q.size(1) == 1 && k_cache.size(2) == q.size(2) && q.size(0) >= 2 &&
          block_table->size(1) >= 32) {
        splits_ = q.size(0) < 8 ? 26 : 13;
      }
    }
    const char* group = std::getenv("INFINIOPS_MARS_GROUPED_DECODE");
    if (group && group[0] == '1' && !group[1] && splits_ == 16 &&
        k_cache.size(2) == 1 && q.size(0) >= 4 && block_table->size(1) <= 32 &&
        q.stride(2) == 128 && q.stride(0) % 4 == 0 && k_cache.IsContiguous() &&
        v_cache.IsContiguous() && out.IsContiguous()) {
      grouped_ = true;
    }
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
    return FlashAttnWithKvcache::supports(
               q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               softmax_scale, causal, window_size, softcap, rotary_interleaved,
               num_splits, return_softmax_lse, out, softmax_lse) &&
           cache_seqlens && block_table && !k && !v && !rotary_cos &&
           !rotary_sin && !cache_batch_idx && !cache_leftpad && !alibi_slopes &&
           !return_softmax_lse && !softmax_lse && softcap == 0.0 &&
           num_splits <= 1 && k_cache.shape() == v_cache.shape() &&
           FitsDescriptor(q) && FitsDescriptor(k_cache) &&
           FitsDescriptor(v_cache) && FitsDescriptor(*cache_seqlens) &&
           q.size(2) <= INT_MAX / q.size(1) && FitsDescriptor(out) &&
           FitsDescriptor(*block_table) && ValidScale(softmax_scale) &&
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
    const auto bytes = static_cast<std::size_t>(q_shape_[0]) *
                       static_cast<std::size_t>(q_shape_[1]) *
                       static_cast<std::size_t>(q_shape_[2]) * sizeof(float);
    if (grouped_) return bytes * 128 * (128 + 1);
    if (splits_ == 1) return bytes;
    return Aligned(bytes) + Aligned(bytes * splits_) + bytes * splits_ * 128;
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
  static size_t Aligned(size_t n) { return (n + 255) & ~size_t(255); }
  int splits_ = 1;
  bool grouped_ = false;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
