#ifndef INFINI_OPS_BASE_HC_HEAD_H_
#define INFINI_OPS_BASE_HC_HEAD_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class HcHead : public Operator<HcHead> {
 public:
  static constexpr bool kAutomaticDefault = true;

  HcHead(Tensor out, const Tensor x, const Tensor hc_fn,
                   const Tensor hc_scale, const Tensor hc_base,
                   const Tensor rms_weight, double eps) {}

  virtual void operator()(Tensor out, const Tensor x, const Tensor hc_fn,
                          const Tensor hc_scale, const Tensor hc_base,
                          const Tensor rms_weight, double eps) const = 0;
};

}  // namespace infini::ops

#endif
