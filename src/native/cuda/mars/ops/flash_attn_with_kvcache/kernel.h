#ifndef INFINI_OPS_MARS_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
#define INFINI_OPS_MARS_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
#include <algorithm>
#include <cstdlib>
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

  bool capture_safe() const override { return true; }

  // A captured graph cannot depend on the contents of the page tables.
  // Only the layout and opt-in are fixed here. Recompute aliases on device.
  const bool cascade_ = [] {
    const char* value = std::getenv("INFINIOPS_MARS_CASCADE");
    return value && value[0] == '1' && value[1] == '\0';
  }();

  int prefix_splits() const {
    return q_shape_.size() == 4 && q_shape_[2] == 28 &&
                   k_cache_shape_.size() == 4 && k_cache_shape_[2] == 4 &&
                   q_shape_[0] <= 16
               ? 16
               : 8;
  }
  bool can_cascade() const {
    return cascade_ && q_shape_.size() == 4 &&
           q_shape_[0] >= (prefix_splits() == 16 ? 4 : 8) &&
           q_shape_[0] <= 64 && q_shape_[1] == 1 && q_shape_[3] == 128 &&
           block_table_shape_.size() == 2 && block_table_shape_[1] <= 32 &&
           k_cache_shape_.size() == 4 && k_cache_shape_[1] == 256;
  }
  // Parallelize long-context, low-batch decode across the KV dimension.
  int splits() const {
    if (q_shape_.size() != 4 || q_shape_[1] != 1 || q_shape_[3] != 128 ||
        block_table_shape_.size() != 2 || block_table_shape_[1] < 4)
      return 1;
    const auto batch = q_shape_[0];
    return batch <= 4 ? 32 : batch <= 16 ? 16 : batch <= 32 ? 8 : 4;
  }

  std::size_t workspace_size_in_bytes() const override {
    if (q_shape_.size() != 4) return 0;
    const auto rows =
        static_cast<std::size_t>(q_shape_[0]) * q_shape_[1] * q_shape_[2];
    const auto aligned = (rows + 63) / 64 * 64;
    const auto scratch =
        aligned +
        (splits() > 1 ? splits() * (aligned + rows * q_shape_[3]) : 0);
    const auto extra = can_cascade()
                           ? (2 + prefix_splits()) * aligned +
                                 rows * (64 + prefix_splits() * 128) + 2304
                           : 0;
    return sizeof(float) * std::max(scratch, extra);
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
