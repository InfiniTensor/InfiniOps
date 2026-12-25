#include "../../../../../providers/ascend/aclnn/flash_attn_with_kvcache/submission.h"
#include <infini/ops/compat/generated.h>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.flash_attn_with_kvcache.0";
class Native
    : public FlashAttnWithKvcache {
 public:
  Native(const Tensor q, Tensor k_cache, Tensor v_cache, Tensor out)
      : Native(q, k_cache, v_cache, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, std::optional<Tensor>{}, std::nullopt,
                 std::nullopt, std::nullopt, std::nullopt, std::nullopt, false,
                 {-1, -1}, 0.0, true, 0, false, out, std::nullopt) {}

  Native(const Tensor q, Tensor k_cache, Tensor v_cache,
           const std::optional<Tensor> k, const std::optional<Tensor> v,
           const std::optional<Tensor> rotary_cos,
           const std::optional<Tensor> rotary_sin, const int64_t cache_seqlens,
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
    Initialize(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               window_size, softcap, num_splits, return_softmax_lse, out,
               softmax_lse);
  }

  Native(const Tensor q, Tensor k_cache, Tensor v_cache,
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
    Initialize(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               window_size, softcap, num_splits, return_softmax_lse, out,
               softmax_lse);
  }

  using FlashAttnWithKvcache::operator();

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
                  std::optional<Tensor> softmax_lse) const override {
    ValidateRuntimeArguments(k, v, rotary_cos, rotary_sin, cache_batch_idx,
                             cache_leftpad, alibi_slopes, window_size, softcap,
                             num_splits, return_softmax_lse, softmax_lse);
    submission_->Run(q, k_cache, v_cache, std::nullopt, cache_seqlens, block_table,
                     softmax_scale, out, static_cast<aclrtStream>(stream_));
    (void)causal;
    (void)rotary_interleaved;
  }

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
                  std::optional<Tensor> softmax_lse) const override {
    ValidateRuntimeArguments(k, v, rotary_cos, rotary_sin, cache_batch_idx,
                             cache_leftpad, alibi_slopes, window_size, softcap,
                             num_splits, return_softmax_lse, softmax_lse);
    submission_->Run(q, k_cache, v_cache, cache_seqlens, std::nullopt, block_table,
                     softmax_scale, out, static_cast<aclrtStream>(stream_));
    (void)causal;
    (void)rotary_interleaved;
  }

 private:
  void Initialize(const Tensor q, [[maybe_unused]] const Tensor k_cache,
                  [[maybe_unused]] const Tensor v_cache,
                  const std::optional<Tensor>& k,
                  const std::optional<Tensor>& v,
                  const std::optional<Tensor>& rotary_cos,
                  const std::optional<Tensor>& rotary_sin,
                  const std::optional<Tensor>& cache_batch_idx,
                  const std::optional<Tensor>& cache_leftpad,
                  const std::optional<Tensor>& block_table,
                  const std::optional<Tensor>& alibi_slopes,
                  const std::vector<int64_t>& window_size, double softcap,
                  int64_t num_splits, bool return_softmax_lse, const Tensor out,
                  const std::optional<Tensor>& softmax_lse) {
    assert(q.size(1) == 1 &&
           "Ascend `FlashAttnWithKvcache` supports single-token decode");
    assert(q.IsContiguous() && k_cache.IsContiguous() &&
           v_cache.IsContiguous() && out.IsContiguous() &&
           "Ascend `FlashAttnWithKvcache` requires contiguous tensors");
    assert(!k.has_value() && !v.has_value() && !rotary_cos.has_value() &&
           !rotary_sin.has_value() && !cache_batch_idx.has_value() &&
           !cache_leftpad.has_value() && !alibi_slopes.has_value() &&
           "Ascend `FlashAttnWithKvcache` does not support optional cache "
           "updates, rotary inputs, cache remapping, left padding, or ALiBi");
    assert(window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
           num_splits == 0 && !return_softmax_lse && !softmax_lse.has_value() &&
           "Ascend `FlashAttnWithKvcache` does not support windowing, "
           "softcap, split execution, or softmax LSE output");

    submission_.emplace(q, out, block_table);
  }

  static void ValidateRuntimeArguments(
      const std::optional<Tensor>& k, const std::optional<Tensor>& v,
      const std::optional<Tensor>& rotary_cos,
      const std::optional<Tensor>& rotary_sin,
      const std::optional<Tensor>& cache_batch_idx,
      const std::optional<Tensor>& cache_leftpad,
      const std::optional<Tensor>& alibi_slopes,
      const std::vector<int64_t>& window_size, double softcap,
      int64_t num_splits, bool return_softmax_lse,
      const std::optional<Tensor>& softmax_lse) {
    assert(!k.has_value() && !v.has_value() && !rotary_cos.has_value() &&
           !rotary_sin.has_value() && !cache_batch_idx.has_value() &&
           !cache_leftpad.has_value() && !alibi_slopes.has_value() &&
           "Ascend `FlashAttnWithKvcache` received an unsupported optional "
           "tensor");
    assert(window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
           num_splits == 0 && !return_softmax_lse && !softmax_lse.has_value() &&
           "Ascend `FlashAttnWithKvcache` received unsupported options");
  }

  std::optional<ascend::aclnn::CachedAttentionSubmission<false>> submission_;
};

void register_cached_attention(sdk::Registry &registry) {
  compat::add_overload<FlashAttnWithKvcache, Native, compat::FlashAttnWithKvcacheOverload0>(
      registry, "FlashAttnWithKvcache", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<FlashAttnWithKvcache, Native, compat::FlashAttnWithKvcacheOverload1>(
      registry, "FlashAttnWithKvcache", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<FlashAttnWithKvcache, Native, compat::FlashAttnWithKvcacheOverload2>(
      registry, "FlashAttnWithKvcache", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_flash_attn_with_kvcache final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_cached_attention(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_flash_attn_with_kvcache)
