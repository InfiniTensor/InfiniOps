#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkFeedForward : public Operator<DsparkFeedForward> {
 public:
  DsparkFeedForward(const Tensor x, const Tensor ids, const Tensor gate,
                    const Tensor route, const Tensor up, const Tensor up_scale,
                    const Tensor down, const Tensor down_scale,
                    const Tensor shared_up, const Tensor shared_us,
                    const Tensor shared_down, const Tensor shared_ds,
                    const int64_t hashed, Tensor routed, Tensor shared) {}
  virtual void operator()(const Tensor x, const Tensor ids, const Tensor gate,
                          const Tensor route, const Tensor up,
                          const Tensor up_scale, const Tensor down,
                          const Tensor down_scale, const Tensor shared_up,
                          const Tensor shared_us, const Tensor shared_down,
                          const Tensor shared_ds, const int64_t hashed,
                          Tensor routed, Tensor shared) const = 0;
};
}  // namespace infini::ops
