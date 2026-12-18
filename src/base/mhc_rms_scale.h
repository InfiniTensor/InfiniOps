#ifndef INFINI_OPS_BASE_MHC_RMS_SCALE_H_
#define INFINI_OPS_BASE_MHC_RMS_SCALE_H_

#include "operator.h"

namespace infini::ops {

// Apply the input's RMS factor to the raw MHC projection.
class MhcRmsScale : public Operator<MhcRmsScale> {
 public:
  MhcRmsScale(const Tensor x, const Tensor mixes, double epsilon, Tensor out) {}
  virtual void operator()(const Tensor x, const Tensor mixes, double epsilon,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
