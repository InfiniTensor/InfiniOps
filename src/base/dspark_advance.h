#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkAdvance : public Operator<DsparkAdvance> {
 public:
  DsparkAdvance(const Tensor anchor, const Tensor start, const Tensor positions,
                const int64_t noise, Tensor query, Tensor pos,
                Tensor draft_pos) {}
  virtual void operator()(const Tensor anchor, const Tensor start,
                          const Tensor positions, const int64_t noise,
                          Tensor query, Tensor pos, Tensor draft_pos) const = 0;
};
}  // namespace infini::ops
