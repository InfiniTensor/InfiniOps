#pragma once

#include "operator.h"

namespace infini::ops {

class RmsNormTokenQuantI8 : public Operator<RmsNormTokenQuantI8> {
 public:
  static constexpr bool kAutomaticDefault = true;

  RmsNormTokenQuantI8(const Tensor x, const Tensor gamma, double epsilon,
                      Tensor normalized, Tensor packed, Tensor scale) {}

  virtual void operator()(const Tensor x, const Tensor gamma, double epsilon,
                          Tensor normalized, Tensor packed,
                          Tensor scale) const = 0;
};

}  // namespace infini::ops
