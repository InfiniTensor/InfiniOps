#ifndef INFINI_OPS_MAMBA_SELECTIVE_SCAN_PRECOMPUTED_A_H_
#define INFINI_OPS_MAMBA_SELECTIVE_SCAN_PRECOMPUTED_A_H_

#include "operator.h"

namespace infini::ops {
// FP32 Mamba recurrence. The caller provides a_negative = -exp(A_log).
// Updates the first batch rows of state in-place.
class MambaSelectiveScanPrecomputedA
    : public Operator<MambaSelectiveScanPrecomputedA> {
 public:
  MambaSelectiveScanPrecomputedA(Tensor out, const Tensor x, const Tensor dt,
                                 const Tensor b, const Tensor c,
                                 const Tensor a_negative, const Tensor d,
                                 const Tensor gate, const Tensor dt_bias,
                                 Tensor state) {}
  virtual void operator()(Tensor out, const Tensor x, const Tensor dt,
                          const Tensor b, const Tensor c,
                          const Tensor a_negative, const Tensor d,
                          const Tensor gate, const Tensor dt_bias,
                          Tensor state) const = 0;
};
}  // namespace infini::ops

#endif
