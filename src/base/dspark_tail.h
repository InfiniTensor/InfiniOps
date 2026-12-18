#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkTail : public Operator<DsparkTail> {
 public:
  DsparkTail(const Tensor x, const int64_t batch, const int64_t length,
             Tensor features) {}
  virtual void operator()(const Tensor x, const int64_t batch,
                          const int64_t length, Tensor features) const = 0;
};
}  // namespace infini::ops
