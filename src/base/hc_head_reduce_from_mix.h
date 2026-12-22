#ifndef INFINI_OPS_BASE_HC_HEAD_REDUCE_FROM_MIX_H_
#define INFINI_OPS_BASE_HC_HEAD_REDUCE_FROM_MIX_H_

#include "operator.h"

namespace infini::ops {

// Collapse the HC axis of [batch, sequence, hc, hidden] using one sigmoid
// coefficient per token and stream. Coefficients are rounded to x.dtype()
// before accumulation, matching DeepSeek V4's head mixing.
class HcHeadReduceFromMix : public Operator<HcHeadReduceFromMix> {
 public:
  HcHeadReduceFromMix(const Tensor x, const Tensor mixes, const Tensor base,
                      const Tensor scale, double epsilon, Tensor out) {}

  virtual void operator()(const Tensor x, const Tensor mixes, const Tensor base,
                          const Tensor scale, double epsilon,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
