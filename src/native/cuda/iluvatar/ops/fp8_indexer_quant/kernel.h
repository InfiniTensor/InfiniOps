#ifndef INFINI_OPS_ILUVATAR_FP8_INDEXER_QUANT_KERNEL_H_
#define INFINI_OPS_ILUVATAR_FP8_INDEXER_QUANT_KERNEL_H_

#include "base/fp8_indexer_quant.h"

namespace infini::ops {

template <>
class Operator<Fp8IndexerQuant, Device::Type::kIluvatar, 0>
    : public Fp8IndexerQuant {
 public:
  using Fp8IndexerQuant::Fp8IndexerQuant;
  using Fp8IndexerQuant::operator();

  void operator()(const Tensor q, const Tensor weights, Tensor q_fp8,
                  Tensor weights_fp32) const override;
};

}  // namespace infini::ops

#endif
