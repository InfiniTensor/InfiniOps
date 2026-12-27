#ifndef INFINI_OPS_ILUVATAR_FP8_INDEXER_LOGITS_KERNEL_H_
#define INFINI_OPS_ILUVATAR_FP8_INDEXER_LOGITS_KERNEL_H_

#include "base/fp8_indexer_logits.h"

namespace infini::ops {

template <>
class Operator<Fp8IndexerLogits, Device::Type::kIluvatar, 0>
    : public Fp8IndexerLogits {
 public:
  using Fp8IndexerLogits::Fp8IndexerLogits;
  using Fp8IndexerLogits::operator();
  bool capture_safe() const override { return true; }

  void operator()(const Tensor q_fp8, const Tensor kv_cache,
                  const Tensor block_tables, const Tensor weights_fp32,
                  const Tensor positions, const Tensor request_ids,
                  Tensor logits) const override;
};

}  // namespace infini::ops

#endif
