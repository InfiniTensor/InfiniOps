#pragma once

#include "operator.h"

namespace infini::ops {

class DynamicQuantI8 : public Operator<DynamicQuantI8> {
 public:
  static constexpr bool kAutomaticDefault = true;

  DynamicQuantI8(const Tensor input, Tensor packed, Tensor scale) {}

  virtual void operator()(const Tensor input, Tensor packed,
                          Tensor scale) const = 0;
};

}  // namespace infini::ops
