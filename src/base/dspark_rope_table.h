#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkRopeTable : public Operator<DsparkRopeTable> {
 public:
  DsparkRopeTable(const Tensor ref, const int64_t compressed, Tensor table) {}
  virtual void operator()(const Tensor ref, const int64_t compressed,
                          Tensor table) const = 0;
};
}  // namespace infini::ops
