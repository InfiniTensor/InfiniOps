#pragma once

#include <cstdint>

#include "operator.h"

namespace infini::ops {

// Distinct contiguous FP32 [N,4,4] buffers. Input already contains
// row_softmax(logits) + eps. Round one normalizes columns only. Each
// remaining round normalizes rows then columns, using sum + eps throughout.
class SinkhornIterations : public Operator<SinkhornIterations> {
 public:
  static constexpr bool kAutomaticDefault = true;

  SinkhornIterations(Tensor out, const Tensor input, float eps,
                     int64_t iterations) {}

  virtual void operator()(Tensor out, const Tensor input, float eps,
                          int64_t iterations) const = 0;
};

}  // namespace infini::ops
