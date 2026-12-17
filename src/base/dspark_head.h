#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkHead : public Operator<DsparkHead> {
 public:
  DsparkHead(const Tensor x, const Tensor fn, const Tensor scale,
             const Tensor base, const Tensor norm, const Tensor weight,
             const int64_t batch, const int64_t length, const int64_t prefill,
             Tensor logits) {}
  virtual void operator()(const Tensor x, const Tensor fn, const Tensor scale,
                          const Tensor base, const Tensor norm,
                          const Tensor weight, const int64_t batch,
                          const int64_t length, const int64_t prefill,
                          Tensor logits) const = 0;
};
}  // namespace infini::ops
