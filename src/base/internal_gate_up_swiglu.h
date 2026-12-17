#ifndef INFINI_OPS_BASE_INTERNAL_GATE_UP_SWIGLU_H_
#define INFINI_OPS_BASE_INTERNAL_GATE_UP_SWIGLU_H_

#include "operator.h"

namespace infini::ops::internal {

// Project with packed `[gate, up]` weights and apply SwiGLU to the result.
class GateUpSwiglu : public Operator<GateUpSwiglu> {
 public:
  GateUpSwiglu(const Tensor input, const Tensor weight, Tensor out) {}

  virtual void operator()(const Tensor input, const Tensor weight,
                          Tensor out) const = 0;
};

}  // namespace infini::ops::internal

#endif
