#pragma once
#include "operator.h"

namespace infini::ops {
// Internal in-place preparation. The caller must retain the selected operator
// for as long as these packed expert weights are used by the model.
class DeepseekV4PackExperts : public Operator<DeepseekV4PackExperts> {
 public:
  DeepseekV4PackExperts(Tensor gate_up, Tensor down) {
    (void)gate_up;
    (void)down;
  }
  virtual void operator()(Tensor gate_up, Tensor down) const = 0;
};
}  // namespace infini::ops
