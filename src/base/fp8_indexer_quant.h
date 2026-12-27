#ifndef INFINI_OPS_BASE_FP8_INDEXER_QUANT_H_
#define INFINI_OPS_BASE_FP8_INDEXER_QUANT_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// FP8-quantize indexer queries: per-group power-of-two scale
//   `2^ceil(log2(absmax/448))` applied to the stored weight (`weights_fp32`).
//   Custom DeepSeek V3.2 DSA indexer op; `q_fp8` holds E4M3 bits in a uint8
//   tensor.
class Fp8IndexerQuant : public Operator<Fp8IndexerQuant> {
 public:
  Fp8IndexerQuant(const Tensor q, const Tensor weights, Tensor q_fp8,
                  Tensor weights_fp32)
      : q_metadata_{q},
        weights_metadata_{weights},
        q_fp8_metadata_{q_fp8},
        weights_fp32_metadata_{weights_fp32},
        device_index_{q.device().index()} {
    Validate(q, weights, q_fp8, weights_fp32);
  }

  virtual void operator()(const Tensor q, const Tensor weights, Tensor q_fp8,
                          Tensor weights_fp32) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor q, const Tensor weights, Tensor q_fp8,
                            Tensor weights_fp32) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(q_metadata_, q) &&
           same_metadata(weights_metadata_, weights) &&
           same_metadata(q_fp8_metadata_, q_fp8) &&
           same_metadata(weights_fp32_metadata_, weights_fp32) &&
           "`Fp8IndexerQuant` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor q_metadata_;
  const Tensor weights_metadata_;
  Tensor q_fp8_metadata_;
  Tensor weights_fp32_metadata_;

 private:
  void Validate(const Tensor q, const Tensor weights, Tensor q_fp8,
                Tensor weights_fp32) const {
    assert(q.ndim() == 3 && q.IsContiguous() &&
           "Fp8IndexerQuant requires contiguous 3D q");
    assert(
        (q.dtype() == DataType::kFloat16 || q.dtype() == DataType::kBFloat16) &&
        "Fp8IndexerQuant requires float16/bfloat16 q");
    assert(weights.ndim() == 2 && weights.size(0) == q.size(0) &&
           weights.size(1) == q.size(1) && weights.dtype() == q.dtype() &&
           "Fp8IndexerQuant requires weights [tokens, heads]");
    assert(q_fp8.ndim() == 3 && q_fp8.size(0) == q.size(0) &&
           q_fp8.size(1) == q.size(1) && q_fp8.size(2) == q.size(2) &&
           q_fp8.dtype() == DataType::kUInt8 &&
           "Fp8IndexerQuant requires uint8 q_fp8 matching q");
    assert(weights_fp32.ndim() == 2 && weights_fp32.size(0) == q.size(0) &&
           weights_fp32.size(1) == q.size(1) &&
           weights_fp32.dtype() == DataType::kFloat32 &&
           "Fp8IndexerQuant requires float32 weights_fp32 [tokens, heads]");
    assert(q.size(2) > 0 && q.size(2) <= 1024 &&
           "Fp8IndexerQuant head_dim in [1, 1024]");
    assert((weights.device() == q.device() && q_fp8.device() == q.device() &&
            weights_fp32.device() == q.device()) &&
           "`Fp8IndexerQuant` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif
