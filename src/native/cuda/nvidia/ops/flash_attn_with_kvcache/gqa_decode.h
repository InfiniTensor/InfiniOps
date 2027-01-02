#ifndef INFINI_OPS_NVIDIA_FLASH_ATTN_WITH_KVCACHE_GQA_DECODE_H_
#define INFINI_OPS_NVIDIA_FLASH_ATTN_WITH_KVCACHE_GQA_DECODE_H_

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include "base/flash_attn_with_kvcache.h"

#define INFINI_NVIDIA_GQA_DECODE_PARAMS(Lengths)                           \
  const Tensor q, Tensor k_cache, Tensor v_cache,                          \
      const std::optional<Tensor> k, const std::optional<Tensor> v,        \
      const std::optional<Tensor> rotary_cos,                              \
      const std::optional<Tensor> rotary_sin, const Lengths cache_seqlens, \
      const std::optional<Tensor> cache_batch_idx,                         \
      const std::optional<Tensor> cache_leftpad,                           \
      const std::optional<Tensor> block_table,                             \
      const std::optional<Tensor> alibi_slopes,                            \
      const std::optional<double> softmax_scale, const bool causal,        \
      const std::vector<int64_t> window_size, const double softcap,        \
      const bool rotary_interleaved, const int64_t num_splits,             \
      const bool return_softmax_lse, Tensor out,                           \
      std::optional<Tensor> softmax_lse

#define INFINI_NVIDIA_GQA_DECODE_VALUES                                \
  q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,    \
      cache_batch_idx, cache_leftpad, block_table, alibi_slopes,       \
      softmax_scale, causal, window_size, softcap, rotary_interleaved, \
      num_splits, return_softmax_lse, out, softmax_lse

namespace infini::ops {

// Pure-CUDA Split-K GQA FlashDecoding provider for single-token decode
// (head_dim in {64, 128, 256, 512}, BF16/FP16, global or sliding window,
// paged or dense HND/NHD KV cache). Always compiled under WITH_NVIDIA with
// zero external FlashAttention dependency, and fully CUDA-Graph capture-safe.
template <>
class Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 2>
    : public FlashAttnWithKvcache {
 public:
  template <typename Lengths>
  static bool supports(INFINI_NVIDIA_GQA_DECODE_PARAMS(Lengths)) {
    if constexpr (!std::is_same_v<Lengths, std::optional<Tensor>>) {
      return false;
    } else {
      if (!FlashAttnWithKvcache::supports(INFINI_NVIDIA_GQA_DECODE_VALUES)) {
        return false;
      }
      if (!cache_seqlens.has_value()) return false;
      if (k || v || rotary_cos || rotary_sin || cache_batch_idx ||
          cache_leftpad || alibi_slopes) {
        return false;
      }
      if (softcap != 0.0 || return_softmax_lse || num_splits > 64) {
        return false;
      }
      if (q.size(1) != 1) return false;
      if (k_cache.shape() != v_cache.shape()) return false;
      const auto head_dim = q.size(3);
      if (head_dim != 64 && head_dim != 128 && head_dim != 256 &&
          head_dim != 512) {
        return false;
      }
      if (!((window_size[0] == -1 && window_size[1] == -1) ||
            (window_size[0] >= 0 &&
             window_size[0] <= std::numeric_limits<int>::max() - 1 &&
             window_size[1] == 0))) {
        return false;
      }
      if (q.stride(3) != 1 || out.stride(3) != 1 || k_cache.stride(3) != 1 ||
          v_cache.stride(3) != 1) {
        return false;
      }
      const size_t align_elems =
          head_dim >= 256 ? 8 : (head_dim == 128 ? 4 : 2);
      if (q.stride(0) % static_cast<int64_t>(align_elems) != 0 ||
          q.stride(2) % static_cast<int64_t>(align_elems) != 0 ||
          out.stride(0) % static_cast<int64_t>(align_elems) != 0 ||
          out.stride(2) % static_cast<int64_t>(align_elems) != 0 ||
          k_cache.stride(0) % static_cast<int64_t>(align_elems) != 0 ||
          k_cache.stride(1) % static_cast<int64_t>(align_elems) != 0 ||
          k_cache.stride(2) % static_cast<int64_t>(align_elems) != 0 ||
          v_cache.stride(0) % static_cast<int64_t>(align_elems) != 0 ||
          v_cache.stride(1) % static_cast<int64_t>(align_elems) != 0 ||
          v_cache.stride(2) % static_cast<int64_t>(align_elems) != 0) {
        return false;
      }
      return true;
    }
  }

  template <typename Lengths>
  static bool supports(const Config& config,
                       INFINI_NVIDIA_GQA_DECODE_PARAMS(Lengths)) {
    (void)config;
    return supports(INFINI_NVIDIA_GQA_DECODE_VALUES);
  }

  static bool supports(const Tensor, Tensor, Tensor, Tensor) { return false; }
  static bool supports(const Config&, const Tensor, Tensor, Tensor, Tensor) {
    return false;
  }

  template <typename Lengths>
  Operator(INFINI_NVIDIA_GQA_DECODE_PARAMS(Lengths))
      : Operator(Config{}, INFINI_NVIDIA_GQA_DECODE_VALUES) {}

  template <typename Lengths>
  Operator(const Config& config, INFINI_NVIDIA_GQA_DECODE_PARAMS(Lengths))
      : FlashAttnWithKvcache{checked_q(config, INFINI_NVIDIA_GQA_DECODE_VALUES),
                             k_cache,
                             v_cache,
                             k,
                             v,
                             rotary_cos,
                             rotary_sin,
                             cache_seqlens,
                             cache_batch_idx,
                             cache_leftpad,
                             block_table,
                             alibi_slopes,
                             softmax_scale,
                             causal,
                             window_size,
                             softcap,
                             rotary_interleaved,
                             num_splits,
                             return_softmax_lse,
                             out,
                             softmax_lse} {
    if constexpr (std::is_same_v<Lengths, std::optional<Tensor>>) {
      prepare(q, k_cache, v_cache, cache_seqlens, block_table, softmax_scale,
              window_size, num_splits, out,
              FlashAttnWithKvcacheConfig::BoundFrom(config));
    }
  }

  ~Operator() override;
  using FlashAttnWithKvcache::operator();

  void operator()(INFINI_NVIDIA_GQA_DECODE_PARAMS(int64_t)) const override {
    std::fprintf(stderr,
                 "%s:%d (%s): NVIDIA GQA decode requires device "
                 "`cache_seqlens` tensor.\n",
                 __FILE__, __LINE__, __func__);
    assert(false && "NVIDIA GQA decode requires device `cache_seqlens` tensor");
    std::abort();
  }

  void operator()(
      INFINI_NVIDIA_GQA_DECODE_PARAMS(std::optional<Tensor>)) const override {
    checked_q(INFINI_NVIDIA_GQA_DECODE_VALUES);
    execute(q, k_cache, v_cache, cache_seqlens, block_table, softmax_scale,
            window_size, num_splits, out);
  }

  bool capture_safe() const override { return true; }
  std::size_t workspace_size_in_bytes() const override;

 private:
  template <typename Lengths>
  static Tensor checked_q(INFINI_NVIDIA_GQA_DECODE_PARAMS(Lengths)) {
    if (!supports(INFINI_NVIDIA_GQA_DECODE_VALUES)) {
      std::fprintf(stderr,
                   "%s:%d (%s): Unsupported NVIDIA GQA decode KV attention "
                   "configuration.\n",
                   __FILE__, __LINE__, __func__);
      assert(false &&
             "Unsupported NVIDIA GQA decode KV attention configuration");
      std::abort();
    }
    return q;
  }

  template <typename Lengths>
  static Tensor checked_q(const Config& config,
                          INFINI_NVIDIA_GQA_DECODE_PARAMS(Lengths)) {
    if (!supports(config, INFINI_NVIDIA_GQA_DECODE_VALUES)) {
      std::fprintf(stderr,
                   "%s:%d (%s): Unsupported NVIDIA GQA decode KV attention "
                   "configuration.\n",
                   __FILE__, __LINE__, __func__);
      assert(false &&
             "Unsupported NVIDIA GQA decode KV attention configuration");
      std::abort();
    }
    return q;
  }

  struct Impl;
  std::shared_ptr<Impl> impl_;
  void prepare(const Tensor& q, Tensor k_cache, Tensor v_cache,
               const std::optional<Tensor>& lengths,
               const std::optional<Tensor>& blocks,
               const std::optional<double>& scale,
               const std::vector<int64_t>& window_size, int64_t splits,
               Tensor out, int64_t logical_bound);
  void execute(const Tensor& q, Tensor k_cache, Tensor v_cache,
               const std::optional<Tensor>& lengths,
               const std::optional<Tensor>& blocks,
               const std::optional<double>& scale,
               const std::vector<int64_t>& window_size, int64_t splits,
               Tensor out) const;
};

}  // namespace infini::ops

#undef INFINI_NVIDIA_GQA_DECODE_PARAMS
#undef INFINI_NVIDIA_GQA_DECODE_VALUES

#endif
