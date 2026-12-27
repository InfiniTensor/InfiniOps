#pragma once

#include "operator.h"

namespace infini::ops {

// Contiguous BF16 [M,K] times TN v2 signed INT4 in INT8 [N,K/2].
// Each 16-byte block holds 16 low then 16 high nibbles (K % 32 == 0).
// Quantize each row to nearest-even INT8 using max(amax * float(1/127), 1e-8).
// Apply the activation scale and 18 * FP32 scale[0,n] to the INT32 dot
// product, then store BF16 [M,N].
class I4Gemv : public Operator<I4Gemv> {
 public:
  static constexpr bool kAutomaticDefault = true;

  I4Gemv(Tensor out, const Tensor x, const Tensor packed_weight,
         const Tensor scale) {}

  virtual void operator()(Tensor out, const Tensor x,
                          const Tensor packed_weight,
                          const Tensor scale) const = 0;
};

}  // namespace infini::ops
