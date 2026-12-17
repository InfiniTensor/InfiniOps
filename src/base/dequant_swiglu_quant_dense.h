#pragma once

#include "operator.h"

namespace infini::ops {

class DequantSwigluQuantDense : public Operator<DequantSwigluQuantDense> {
 public:
  static constexpr bool kAutomaticDefault = true;

  DequantSwigluQuantDense(const Tensor accumulator, const Tensor weight_scale,
                          const Tensor activation_scale, double clamp,
                          Tensor packed, Tensor scale) {}

  virtual void operator()(const Tensor accumulator, const Tensor weight_scale,
                          const Tensor activation_scale, double clamp,
                          Tensor packed, Tensor scale) const = 0;
};

}  // namespace infini::ops
