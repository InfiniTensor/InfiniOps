#pragma once

#include "operator.h"

namespace infini::ops {

// Contiguous BF16 [M,K] times signed INT8 [N,K], with FP32 scale [1,N].
// Quantize each row to nearest-even INT8 using max(amax * float(1/127), 1e-8).
// Store BF16 [M,N] after scaling the INT32 dot as (float(dot) * sx) * scale.
// Iluvatar requires K divisible by 4 and M * (K + 4) bytes of workspace.
class I8Gemv : public Operator<I8Gemv> {
 public:
  static constexpr bool kAutomaticDefault = true;

  I8Gemv(Tensor out, const Tensor x, const Tensor weight, const Tensor scale) {}

  virtual void operator()(Tensor out, const Tensor x, const Tensor weight,
                          const Tensor scale) const = 0;
};

}  // namespace infini::ops
