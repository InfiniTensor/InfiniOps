#ifndef INFINI_OPS_ILUVATAR_FUSED_FP8_INDEXER_KERNEL_H_
#define INFINI_OPS_ILUVATAR_FUSED_FP8_INDEXER_KERNEL_H_

#include "base/fused_fp8_indexer.h"

namespace infini::ops {

template <>
class Operator<FusedFp8Indexer, Device::Type::kIluvatar, 0>
    : public FusedFp8Indexer {
 public:
  bool capture_safe() const override { return true; }
  using FusedFp8Indexer::FusedFp8Indexer;
  using FusedFp8Indexer::operator();

  void operator()(const Tensor q_raw, const Tensor k_weights,
                  const Tensor norm_weight, const Tensor norm_bias,
                  const Tensor positions, const Tensor cos_sin_cache,
                  const Tensor slot_mapping, const int64_t rope_dim,
                  const double eps, const double weights_scale, Tensor q_fp8,
                  Tensor weights_fp32, Tensor k_cache) const override;
};

}  // namespace infini::ops

#endif
