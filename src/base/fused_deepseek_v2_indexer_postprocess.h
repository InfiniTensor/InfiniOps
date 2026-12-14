#ifndef INFINI_OPS_BASE_FUSED_DEEPSEEK_V2_INDEXER_POSTPROCESS_H_
#define INFINI_OPS_BASE_FUSED_DEEPSEEK_V2_INDEXER_POSTPROCESS_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// Fused DeepSeek V3.2 / GLM DSA indexer post-processing: norm, RoPE, FP8 weight
// quantization and cache append.
class FusedDeepseekV2IndexerPostprocess
    : public Operator<FusedDeepseekV2IndexerPostprocess> {
 public:
  FusedDeepseekV2IndexerPostprocess(
      const Tensor q, const Tensor kw, const Tensor norm_weight,
      const Tensor norm_bias, const Tensor positions,
      const Tensor cos_sin_cache, const int64_t num_cache_tokens,
      const bool is_neox, const double eps, const double weights_scale,
      const Tensor slot_mapping, Tensor q_out, Tensor k_out, Tensor weights_out,
      Tensor kv_cache)
      : q_metadata_{q},
        kw_metadata_{kw},
        norm_weight_metadata_{norm_weight},
        norm_bias_metadata_{norm_bias},
        positions_metadata_{positions},
        cos_sin_cache_metadata_{cos_sin_cache},
        slot_mapping_metadata_{slot_mapping},
        q_out_metadata_{q_out},
        k_out_metadata_{k_out},
        weights_out_metadata_{weights_out},
        kv_cache_metadata_{kv_cache},
        num_cache_tokens_{num_cache_tokens},
        is_neox_{is_neox},
        eps_{eps},
        weights_scale_{weights_scale},
        device_index_{q.device().index()} {
    Validate(q, kw, norm_weight, norm_bias, positions, cos_sin_cache,
             num_cache_tokens, is_neox, eps, weights_scale, slot_mapping, q_out,
             k_out, weights_out, kv_cache);
  }

  virtual void operator()(const Tensor q, const Tensor kw,
                          const Tensor norm_weight, const Tensor norm_bias,
                          const Tensor positions, const Tensor cos_sin_cache,
                          const int64_t num_cache_tokens, const bool is_neox,
                          const double eps, const double weights_scale,
                          const Tensor slot_mapping, Tensor q_out, Tensor k_out,
                          Tensor weights_out, Tensor kv_cache) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor q, const Tensor kw,
                            const Tensor norm_weight, const Tensor norm_bias,
                            const Tensor positions, const Tensor cos_sin_cache,
                            const int64_t num_cache_tokens, const bool is_neox,
                            const double eps, const double weights_scale,
                            const Tensor slot_mapping, Tensor q_out,
                            Tensor k_out, Tensor weights_out,
                            Tensor kv_cache) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(q_metadata_, q) && same_metadata(kw_metadata_, kw) &&
           same_metadata(norm_weight_metadata_, norm_weight) &&
           same_metadata(norm_bias_metadata_, norm_bias) &&
           same_metadata(positions_metadata_, positions) &&
           same_metadata(cos_sin_cache_metadata_, cos_sin_cache) &&
           same_metadata(slot_mapping_metadata_, slot_mapping) &&
           same_metadata(q_out_metadata_, q_out) &&
           same_metadata(k_out_metadata_, k_out) &&
           same_metadata(weights_out_metadata_, weights_out) &&
           same_metadata(kv_cache_metadata_, kv_cache) &&
           num_cache_tokens == num_cache_tokens_ && is_neox == is_neox_ &&
           eps == eps_ && weights_scale == weights_scale_ &&
           "`FusedDeepseekV2IndexerPostprocess` call metadata must match "
           "descriptor");
  }

  int device_index_{0};

  const Tensor q_metadata_;
  const Tensor kw_metadata_;
  const Tensor norm_weight_metadata_;
  const Tensor norm_bias_metadata_;
  const Tensor positions_metadata_;
  const Tensor cos_sin_cache_metadata_;
  const Tensor slot_mapping_metadata_;
  Tensor q_out_metadata_;
  Tensor k_out_metadata_;
  Tensor weights_out_metadata_;
  Tensor kv_cache_metadata_;
  const int64_t num_cache_tokens_{};
  const bool is_neox_{};
  const double eps_{};
  const double weights_scale_{};

 private:
  void Validate(const Tensor q, const Tensor kw, const Tensor norm_weight,
                const Tensor norm_bias, const Tensor positions,
                const Tensor cos_sin_cache, const int64_t num_cache_tokens,
                const bool is_neox, const double eps,
                const double weights_scale, const Tensor slot_mapping,
                Tensor q_out, Tensor k_out, Tensor weights_out,
                Tensor kv_cache) const {
    assert(
        (kw.device() == q.device() && norm_weight.device() == q.device() &&
         norm_bias.device() == q.device() && positions.device() == q.device() &&
         cos_sin_cache.device() == q.device() &&
         slot_mapping.device() == q.device() && q_out.device() == q.device() &&
         k_out.device() == q.device() && weights_out.device() == q.device() &&
         kv_cache.device() == q.device()) &&
        "`FusedDeepseekV2IndexerPostprocess` requires all tensors on the same "
        "device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_FUSED_DEEPSEEK_V2_INDEXER_POSTPROCESS_H_
