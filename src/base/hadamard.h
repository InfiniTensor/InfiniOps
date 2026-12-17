#ifndef INFINI_OPS_BASE_HADAMARD_H_
#define INFINI_OPS_BASE_HADAMARD_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Normalized Walsh-Hadamard transform on the last dimension; exact in-place
// input/output is supported.
class Hadamard : public Operator<Hadamard> {
 public:
  Hadamard(const Tensor input, Tensor out) {
    assert(input.ndim() > 0 && input.shape() == out.shape());
    assert(input.dtype() == out.dtype() && input.device() == out.device());
  }
  virtual void operator()(const Tensor input, Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
