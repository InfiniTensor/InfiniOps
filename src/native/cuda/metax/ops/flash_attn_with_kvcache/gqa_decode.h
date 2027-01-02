#ifndef INFINI_OPS_GQA_DECODE_V2_H_
#define INFINI_OPS_GQA_DECODE_V2_H_

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include "base/flash_attn_with_kvcache.h"

// Portable target selector for Mars X203 (HPCC htcore1002) and MetaX C550
// (MACA xcore1002). Both architectures have warpSize=64, 104 SMs, 64 KB smem,
// and ~1,520 GB/s HBM GEMV bandwidth.
#if !defined(INFINI_GQA_DECODE_TARGET_METAX) && \
    !defined(INFINI_GQA_DECODE_TARGET_MARS)
#if defined(__MACA__) || defined(__MXCC__) || \
    (defined(WITH_METAX) && !defined(WITH_MARS))
#define INFINI_GQA_DECODE_TARGET_METAX 1
#else
#define INFINI_GQA_DECODE_TARGET_MARS 1
#endif
#endif

#if defined(INFINI_GQA_DECODE_TARGET_METAX)
#define INFINI_GQA_DECODE_DEVICE Device::Type::kMetax
#define INFINI_GQA_DECODE_TAG "MetaX"
#else
#define INFINI_GQA_DECODE_DEVICE Device::Type::kMars
#define INFINI_GQA_DECODE_TAG "Mars"
#endif

#define INFINI_GQA_DECODE_V2_PARAMS(Lengths)                               \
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

#define INFINI_GQA_DECODE_V2_VALUES                                    \
  q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,    \
      cache_batch_idx, cache_leftpad, block_table, alibi_slopes,       \
      softmax_scale, causal, window_size, softcap, rotary_interleaved, \
      num_splits, return_softmax_lse, out, softmax_lse

namespace infini::ops {

// Portable register-tiled FlashDecoding v2 for single-token GQA decode on
// Mars X203 (HPCC) and MetaX C550 (MACA):
//   - head_dim in {128, 256, 512}, BF16/FP16, global or sliding window,
//     dense HND/NHD or paged KV cache.
//   - Zero s_kv / s_scores / s_p staging: pipelined uint4 K+V global reads
//     with register-resident Q & O_acc, wave-64 butterfly dot reductions
//     (0 __syncthreads() in token loop), skip-rescale fast path when
//     score <= m_prev, and only 8.3 KB static shared memory (high occupancy).
//   - Adaptive Split-K targeting 104 SMs with balanced integer token ranges
//     (zero idle splits for active_len >= 64; single-split for active_len <
//     64).
//   - Fast uint4/float4 Combine kernel with zero __syncthreads().
//   - Exactness modes:
//       * head_dim <= 256 (sliding): base-2 exp2f online softmax + BF16/FP16
//         P rounding (mirrors flash_attn_2_cuda.fwd / libmcFlashAttn).
//       * head_dim == 512 (full): pure FP32 Q@K^T scores, FP32 expf online
//         softmax, and FP32 P@V (verified ATen math ref_vs_f32_max = 0.0).
//   - Zero C++ exceptions, capture_safe() = true (fallback_ws in prepare()).
template <>
class Operator<FlashAttnWithKvcache, INFINI_GQA_DECODE_DEVICE, 2>
    : public FlashAttnWithKvcache {
 public:
  template <typename Lengths>
  static bool supports(INFINI_GQA_DECODE_V2_PARAMS(Lengths)) {
    if constexpr (!std::is_same_v<Lengths, std::optional<Tensor>>) {
      return false;
    } else {
      if (!FlashAttnWithKvcache::supports(INFINI_GQA_DECODE_V2_VALUES)) {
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
      if (q.device().type() != INFINI_GQA_DECODE_DEVICE ||
          k_cache.device() != q.device() || v_cache.device() != q.device() ||
          out.device() != q.device()) {
        return false;
      }
      if (cache_seqlens->dtype() != DataType::kInt32 ||
          cache_seqlens->device() != q.device()) {
        return false;
      }
      if (block_table.has_value() &&
          (block_table->dtype() != DataType::kInt32 ||
           block_table->device() != q.device())) {
        return false;
      }
      if (q.size(1) != 1) return false;
      if (k_cache.shape() != v_cache.shape()) return false;
      const auto head_dim = q.size(3);
      if (head_dim != 128 && head_dim != 256 && head_dim != 512) {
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
      constexpr std::uintptr_t kAlignBytes = 16;
      if ((q.data() != nullptr &&
           reinterpret_cast<std::uintptr_t>(q.data()) % kAlignBytes != 0) ||
          (k_cache.data() != nullptr &&
           reinterpret_cast<std::uintptr_t>(k_cache.data()) % kAlignBytes !=
               0) ||
          (v_cache.data() != nullptr &&
           reinterpret_cast<std::uintptr_t>(v_cache.data()) % kAlignBytes !=
               0) ||
          (out.data() != nullptr &&
           reinterpret_cast<std::uintptr_t>(out.data()) % kAlignBytes != 0)) {
        return false;
      }
      constexpr int64_t kAlignElems = 8;
      if (q.stride(0) % kAlignElems != 0 || q.stride(2) % kAlignElems != 0 ||
          out.stride(0) % kAlignElems != 0 ||
          out.stride(2) % kAlignElems != 0 ||
          k_cache.stride(0) % kAlignElems != 0 ||
          k_cache.stride(1) % kAlignElems != 0 ||
          k_cache.stride(2) % kAlignElems != 0 ||
          v_cache.stride(0) % kAlignElems != 0 ||
          v_cache.stride(1) % kAlignElems != 0 ||
          v_cache.stride(2) % kAlignElems != 0) {
        return false;
      }
      return true;
    }
  }

  template <typename Lengths>
  static bool supports(const Config& config,
                       INFINI_GQA_DECODE_V2_PARAMS(Lengths)) {
    (void)config;
    return supports(INFINI_GQA_DECODE_V2_VALUES);
  }

  static bool supports(const Tensor, Tensor, Tensor, Tensor) { return false; }
  static bool supports(const Config&, const Tensor, Tensor, Tensor, Tensor) {
    return false;
  }

  template <typename Lengths>
  Operator(INFINI_GQA_DECODE_V2_PARAMS(Lengths))
      : Operator(Config{}, INFINI_GQA_DECODE_V2_VALUES) {}

  template <typename Lengths>
  Operator(const Config& config, INFINI_GQA_DECODE_V2_PARAMS(Lengths))
      : FlashAttnWithKvcache{checked_q(config, INFINI_GQA_DECODE_V2_VALUES),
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

  void operator()(INFINI_GQA_DECODE_V2_PARAMS(int64_t)) const override {
    assert(false && INFINI_GQA_DECODE_TAG
           " GQA decode v2 requires device cache_seqlens tensor");
  }

  void operator()(
      INFINI_GQA_DECODE_V2_PARAMS(std::optional<Tensor>)) const override {
    checked_q(INFINI_GQA_DECODE_V2_VALUES);
    execute(q, k_cache, v_cache, cache_seqlens, block_table, softmax_scale,
            window_size, num_splits, out);
  }

  bool capture_safe() const override { return true; }
  std::size_t workspace_size_in_bytes() const override;

 private:
  template <typename Lengths>
  static Tensor checked_q(INFINI_GQA_DECODE_V2_PARAMS(Lengths)) {
    assert(supports(INFINI_GQA_DECODE_V2_VALUES) &&
           "unsupported " INFINI_GQA_DECODE_TAG " GQA decode v2 configuration");
    return q;
  }

  template <typename Lengths>
  static Tensor checked_q(const Config& config,
                          INFINI_GQA_DECODE_V2_PARAMS(Lengths)) {
    assert(supports(config, INFINI_GQA_DECODE_V2_VALUES) &&
           "unsupported " INFINI_GQA_DECODE_TAG " GQA decode v2 configuration");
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

#undef INFINI_GQA_DECODE_V2_PARAMS
#undef INFINI_GQA_DECODE_V2_VALUES

#endif
