#ifndef INFINI_OPS_BASE_FUSED_FP8_INDEXER_H_
#define INFINI_OPS_BASE_FUSED_FP8_INDEXER_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// Fused DSA indexer preprocessing for one token batch: RoPE on the raw
//   queries (GPT-J interleaved pairs), FP8 quantization of q, RMSNorm + RoPE on
//   the indexer keys, and the paged indexer cache write. `k_weights` is
//   `[tokens, head_dim + num_heads]` (k vector then per-head weights); the
//   cache is `[blocks, block_size, head_dim + 4]` (E4M3 keys + one fp32 scale
//   per token).
class FusedFp8Indexer : public Operator<FusedFp8Indexer> {
 public:
  FusedFp8Indexer(const Tensor q_raw, const Tensor k_weights,
                  const Tensor norm_weight, const Tensor norm_bias,
                  const Tensor positions, const Tensor cos_sin_cache,
                  const Tensor slot_mapping, const int64_t rope_dim,
                  const double eps, const double weights_scale, Tensor q_fp8,
                  Tensor weights_fp32, Tensor k_cache)
      : q_raw_metadata_{q_raw},
        k_weights_metadata_{k_weights},
        norm_weight_metadata_{norm_weight},
        norm_bias_metadata_{norm_bias},
        positions_metadata_{positions},
        cos_sin_cache_metadata_{cos_sin_cache},
        slot_mapping_metadata_{slot_mapping},
        rope_dim_{rope_dim},
        eps_{eps},
        weights_scale_{weights_scale},
        q_fp8_metadata_{q_fp8},
        weights_fp32_metadata_{weights_fp32},
        k_cache_metadata_{k_cache},
        device_index_{q_raw.device().index()} {
    Validate(q_raw, k_weights, norm_weight, norm_bias, positions, cos_sin_cache,
             slot_mapping, rope_dim, eps, weights_scale, q_fp8, weights_fp32,
             k_cache);
  }

  virtual void operator()(const Tensor q_raw, const Tensor k_weights,
                          const Tensor norm_weight, const Tensor norm_bias,
                          const Tensor positions, const Tensor cos_sin_cache,
                          const Tensor slot_mapping, const int64_t rope_dim,
                          const double eps, const double weights_scale,
                          Tensor q_fp8, Tensor weights_fp32,
                          Tensor k_cache) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor q_raw, const Tensor k_weights,
                            const Tensor norm_weight, const Tensor norm_bias,
                            const Tensor positions, const Tensor cos_sin_cache,
                            const Tensor slot_mapping, const int64_t rope_dim,
                            const double eps, const double weights_scale,
                            Tensor q_fp8, Tensor weights_fp32,
                            Tensor k_cache) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(q_raw_metadata_, q_raw) &&
           same_metadata(k_weights_metadata_, k_weights) &&
           same_metadata(norm_weight_metadata_, norm_weight) &&
           same_metadata(norm_bias_metadata_, norm_bias) &&
           same_metadata(positions_metadata_, positions) &&
           same_metadata(cos_sin_cache_metadata_, cos_sin_cache) &&
           same_metadata(slot_mapping_metadata_, slot_mapping) &&
           same_metadata(q_fp8_metadata_, q_fp8) &&
           same_metadata(weights_fp32_metadata_, weights_fp32) &&
           same_metadata(k_cache_metadata_, k_cache) && rope_dim == rope_dim_ &&
           eps == eps_ && weights_scale == weights_scale_ &&
           "`FusedFp8Indexer` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor q_raw_metadata_;
  const Tensor k_weights_metadata_;
  const Tensor norm_weight_metadata_;
  const Tensor norm_bias_metadata_;
  const Tensor positions_metadata_;
  const Tensor cos_sin_cache_metadata_;
  const Tensor slot_mapping_metadata_;
  const int64_t rope_dim_{};
  const double eps_{};
  const double weights_scale_{};
  Tensor q_fp8_metadata_;
  Tensor weights_fp32_metadata_;
  Tensor k_cache_metadata_;

 private:
  void Validate(const Tensor q_raw, const Tensor k_weights,
                const Tensor norm_weight, const Tensor norm_bias,
                const Tensor positions, const Tensor cos_sin_cache,
                const Tensor slot_mapping, const int64_t rope_dim,
                const double eps, const double weights_scale, Tensor q_fp8,
                Tensor weights_fp32, Tensor k_cache) const {
    assert(q_raw.ndim() == 3 && q_raw.IsContiguous() &&
           "FusedFp8Indexer requires contiguous 3D q_raw");
    assert((q_raw.dtype() == DataType::kFloat16 ||
            q_raw.dtype() == DataType::kBFloat16) &&
           "FusedFp8Indexer requires float16/bfloat16 inputs");
    const size_t num_heads = q_raw.size(1);
    const size_t head_dim = q_raw.size(2);
    const size_t num_tokens = q_raw.size(0);
    assert(k_weights.ndim() == 2 && k_weights.size(0) == num_tokens &&
           k_weights.size(1) == head_dim + num_heads &&
           k_weights.dtype() == q_raw.dtype() &&
           "FusedFp8Indexer requires k_weights [tokens, head_dim + num_heads]");
    assert(norm_weight.numel() == head_dim && norm_bias.numel() == head_dim &&
           norm_weight.dtype() == q_raw.dtype() &&
           norm_bias.dtype() == q_raw.dtype() &&
           "FusedFp8Indexer requires norm weight/bias of shape [head_dim]");
    assert(positions.numel() == num_tokens &&
           positions.dtype() == DataType::kInt64 &&
           slot_mapping.numel() == num_tokens &&
           slot_mapping.dtype() == DataType::kInt64 &&
           "FusedFp8Indexer requires int64 positions/slot_mapping [tokens]");
    assert(cos_sin_cache.dtype() == q_raw.dtype() &&
           cos_sin_cache.size(1) == static_cast<size_t>(rope_dim) &&
           "FusedFp8Indexer requires cos_sin_cache [max_positions, rope_dim]");
    assert(q_fp8.ndim() == 3 && q_fp8.size(0) == q_raw.size(0) &&
           q_fp8.size(1) == q_raw.size(1) && q_fp8.size(2) == q_raw.size(2) &&
           q_fp8.dtype() == DataType::kUInt8 &&
           "FusedFp8Indexer requires uint8 q_fp8 matching q_raw");
    assert(weights_fp32.ndim() == 2 && weights_fp32.size(0) == num_tokens &&
           weights_fp32.size(1) == num_heads &&
           weights_fp32.dtype() == DataType::kFloat32 &&
           "FusedFp8Indexer requires weights_fp32 [tokens, num_heads]");
    assert(k_cache.ndim() == 3 && k_cache.dtype() == DataType::kUInt8 &&
           k_cache.size(2) == head_dim + sizeof(float) &&
           "FusedFp8Indexer requires uint8 k_cache [blocks, block_size, "
           "head_dim + 4]");
    assert(rope_dim % 2 == 0 && eps > 0.0 && weights_scale > 0.0 &&
           "FusedFp8Indexer requires even rope_dim, positive eps and "
           "weights_scale");
    assert((k_weights.device() == q_raw.device() &&
            norm_weight.device() == q_raw.device() &&
            norm_bias.device() == q_raw.device() &&
            positions.device() == q_raw.device() &&
            cos_sin_cache.device() == q_raw.device() &&
            slot_mapping.device() == q_raw.device() &&
            q_fp8.device() == q_raw.device() &&
            weights_fp32.device() == q_raw.device() &&
            k_cache.device() == q_raw.device()) &&
           "`FusedFp8Indexer` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif
