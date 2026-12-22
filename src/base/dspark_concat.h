#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkConcat : public Operator<DsparkConcat> {
 public:
  DsparkConcat(const std::vector<Tensor> parts, const int64_t axis,
               Tensor out) {}
  virtual void operator()(const std::vector<Tensor> parts, const int64_t axis,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
