#pragma once

#include "operator.h"

namespace infini::ops {

// The routed sum is rounded to BF16 before the separate shared expert is
// added. No weights are applied here; the down projection already used them.
class MoeUnpermuteAdd : public Operator<MoeUnpermuteAdd> {
 public:
  MoeUnpermuteAdd(const Tensor routed, const Tensor row_map,
                  const Tensor shared, Tensor out) {}
  virtual void operator()(const Tensor routed, const Tensor row_map,
                          const Tensor shared, Tensor out) const = 0;
};

}  // namespace infini::ops
