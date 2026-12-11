#include <limits>
#include <memory>
#include <type_traits>

#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/flashattention/attention/submission.h"

// These macros only spell the existing public overloads, not a second API.
#define INFINI_NATIVE_KVCACHE_PARAMS(Lengths)                              \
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
#define INFINI_NATIVE_KVCACHE_VALUES                                   \
  q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,    \
      cache_batch_idx, cache_leftpad, block_table, alibi_slopes,       \
      softmax_scale, causal, window_size, softcap, rotary_interleaved, \
      num_splits, return_softmax_lse, out, softmax_lse

namespace infini::ops {
namespace {

// Native inference provider: rounded kernel widths, read-only cache, global or
// finite left-window/right-zero attention, no ALiBi/softcap.
class NvidiaKvAttention
    : public FlashAttnWithKvcache {
 public:
  template <typename Lengths>
  static bool supports(INFINI_NATIVE_KVCACHE_PARAMS(Lengths)) {
    if constexpr (!std::is_same_v<Lengths, std::optional<Tensor>>) {
      return false;  // Scalar metadata needs a separate prepared device buffer.
    } else {
      return FlashAttnWithKvcache::supports(INFINI_NATIVE_KVCACHE_VALUES) &&
             !k && !v && !rotary_cos && !rotary_sin && !cache_batch_idx &&
             !cache_leftpad && !alibi_slopes &&
             ((window_size[0] == -1 && window_size[1] == -1) ||
              (window_size[0] >= 0 &&
               window_size[0] <= std::numeric_limits<int>::max() - 127 &&
               window_size[1] == 0)) &&
             softcap == 0.0 && num_splits <= 128 && !return_softmax_lse &&
             nvidia_flashattention::KvSubmission::supports_layout(q, k_cache, v_cache, cache_seqlens, block_table,
                              out);
    }
  }

  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       Tensor out) {
    return FlashAttnWithKvcache::supports(q, k_cache, v_cache, out) &&
           nvidia_flashattention::KvSubmission::supports_layout(q, k_cache, v_cache, {}, {}, out);
  }

  template <typename Lengths>
  static bool supports(const Config& config,
                       INFINI_NATIVE_KVCACHE_PARAMS(Lengths)) {
    if constexpr (!std::is_same_v<Lengths, std::optional<Tensor>>) {
      return false;
    } else {
      if (!supports(INFINI_NATIVE_KVCACHE_VALUES)) return false;
      const auto bound = FlashAttnWithKvcacheConfig::BoundFrom(config);
      if (bound == 0) return true;
      const auto capacity = block_table ? block_table->size(1) * k_cache.size(1)
                                        : k_cache.size(1);
      return bound <= std::numeric_limits<int>::max() - 127 &&
             static_cast<std::uint64_t>(bound) <= capacity &&
             (cache_seqlens.has_value() ||
              static_cast<std::uint64_t>(bound) == capacity);
    }
  }

  static bool supports(const Config& config, const Tensor q, Tensor k_cache,
                       Tensor v_cache, Tensor out) {
    const auto bound = FlashAttnWithKvcacheConfig::BoundFrom(config);
    return supports(q, k_cache, v_cache, out) &&
           (bound == 0 ||
            (bound <= std::numeric_limits<int>::max() - 127 &&
             static_cast<std::uint64_t>(bound) == k_cache.size(1)));
  }

  template <typename Lengths>
  NvidiaKvAttention(INFINI_NATIVE_KVCACHE_PARAMS(Lengths))
      : NvidiaKvAttention(Config{}, INFINI_NATIVE_KVCACHE_VALUES) {}

  template <typename Lengths>
  NvidiaKvAttention(const Config& config, INFINI_NATIVE_KVCACHE_PARAMS(Lengths))
      : FlashAttnWithKvcache{checked_q(config, INFINI_NATIVE_KVCACHE_VALUES),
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
      submission_.prepare(q, k_cache, v_cache, cache_seqlens, block_table, softmax_scale, causal,
                          window_size, num_splits, out, FlashAttnWithKvcacheConfig::BoundFrom(config));
    }
  }

  NvidiaKvAttention(const Tensor q, Tensor k_cache, Tensor v_cache, Tensor out)
      : NvidiaKvAttention(q, k_cache, v_cache, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, std::optional<Tensor>{}, std::nullopt,
                 std::nullopt, std::nullopt, std::nullopt, std::nullopt, false,
                 {-1, -1}, 0.0, true, 0, false, out, std::nullopt) {}
  NvidiaKvAttention(const Config& config, const Tensor q, Tensor k_cache, Tensor v_cache,
           Tensor out)
      : NvidiaKvAttention(config, q, k_cache, v_cache, std::nullopt, std::nullopt,
                 std::nullopt, std::nullopt, std::optional<Tensor>{},
                 std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, false, {-1, -1}, 0.0, true, 0, false, out,
                 std::nullopt) {}
  ~NvidiaKvAttention() override = default;
  using FlashAttnWithKvcache::operator();

  void operator()(INFINI_NATIVE_KVCACHE_PARAMS(int64_t)) const override {
    throw std::invalid_argument(
        "native KV Attention requires device length metadata");
  }
  void operator()(
      INFINI_NATIVE_KVCACHE_PARAMS(std::optional<Tensor>)) const override {
    checked_q(INFINI_NATIVE_KVCACHE_VALUES);
    execute(q, k_cache, v_cache, cache_seqlens, block_table, softmax_scale,
            causal, window_size, num_splits, out);
  }

  // Graph callers must supply stable external workspace for the graph lifetime.
  bool capture_safe() const override { return true; }
  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

 private:
  template <typename Lengths>
  static Tensor checked_q(INFINI_NATIVE_KVCACHE_PARAMS(Lengths)) {
    if (!supports(INFINI_NATIVE_KVCACHE_VALUES)) {
      throw std::invalid_argument(
          "unsupported native KV Attention configuration");
    }
    return q;
  }
  template <typename Lengths>
  static Tensor checked_q(const Config& config,
                          INFINI_NATIVE_KVCACHE_PARAMS(Lengths)) {
    if (!supports(config, INFINI_NATIVE_KVCACHE_VALUES)) {
      throw std::invalid_argument(
          "unsupported native KV Attention logical bound");
    }
    return q;
  }
  void execute(const Tensor &q, const Tensor &k, const Tensor &v,
               const std::optional<Tensor> &lengths, const std::optional<Tensor> &blocks,
               std::optional<double> scale, bool causal, const std::vector<int64_t> &window_size,
               int64_t splits, const Tensor &out) const {
    if (q.shape() != q_shape_ || q.strides() != q_strides_ ||
        k.shape() != k_cache_shape_ || k.strides() != k_cache_strides_ ||
        v.shape() != v_cache_shape_ || v.strides() != v_cache_strides_ ||
        out.shape() != out_shape_ || out.strides() != out_strides_ ||
        (blocks ? Tensor::Shape{blocks->shape()} : Tensor::Shape{}) !=
            block_table_shape_ ||
        (blocks ? Tensor::Strides{blocks->strides()} : Tensor::Strides{}) !=
            block_table_strides_ ||
        q.device().index() != device_index_ || q.dtype() != q_dtype_ ||
        !submission_.matches_configuration(lengths.has_value(), scale, causal, window_size, splits))
      throw std::invalid_argument("native Attention prepared metadata changed");
    submission_.run(static_cast<cudaStream_t>(stream_), workspace_, workspace_size_in_bytes_,
                    q, k, v, lengths, blocks, out);
  }
  nvidia_flashattention::KvSubmission submission_;
};

}  // namespace

#undef INFINI_NATIVE_KVCACHE_PARAMS
#undef INFINI_NATIVE_KVCACHE_VALUES

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_flash_attn_with_kvcache_0(Registry &registry) {
#if INFINIOPS_LEGACY_NVIDIA_KV_ATTENTION_FUSED
  constexpr auto storage = compat::legacy_fused_object;
#else
  constexpr auto storage = compat::legacy_interface_only;
#endif
  constexpr auto id = "lm.native.nvidia.flash_attn_with_kvcache.0";
  compat::add_overload<FlashAttnWithKvcache, NvidiaKvAttention, compat::FlashAttnWithKvcacheOverload0>(
      registry, "FlashAttnWithKvcache", id, Device::Type::kNvidia, 0, storage);
  compat::add_overload<FlashAttnWithKvcache, NvidiaKvAttention, compat::FlashAttnWithKvcacheOverload1>(
      registry, "FlashAttnWithKvcache", id, Device::Type::kNvidia, 0, storage);
  compat::add_overload<FlashAttnWithKvcache, NvidiaKvAttention, compat::FlashAttnWithKvcacheOverload2>(
      registry, "FlashAttnWithKvcache", id, Device::Type::kNvidia, 0, storage);
}
} // namespace sdk
} // namespace infini::ops
