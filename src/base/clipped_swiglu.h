#pragma once

#include "operator.h"

namespace infini::ops {

// Separate contiguous BF16 matrices, FP32 arithmetic, one BF16 rounding.
// out = silu(min(gate, limit)) * clamp(up, -limit, limit).
class ClippedSwiglu : public Operator<ClippedSwiglu> {
 public:
  static constexpr bool kAutomaticDefault = true;

  ClippedSwiglu(Tensor out, const Tensor gate, const Tensor up, float limit) {}

  virtual void operator()(Tensor out, const Tensor gate, const Tensor up,
                          float limit) const = 0;
};

}  // namespace infini::ops
