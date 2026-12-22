#pragma once
#include "base/dspark_feed_forward.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkFeedForward, Device::Type::kMars, 16> final
    : public DsparkFeedForward {
 public:
  using DsparkFeedForward::DsparkFeedForward;
  void operator()(const Tensor x, const Tensor ids, const Tensor gate,
                  const Tensor route, const Tensor up, const Tensor up_scale,
                  const Tensor down, const Tensor down_scale,
                  const Tensor shared_up, const Tensor shared_us,
                  const Tensor shared_down, const Tensor shared_ds,
                  const int64_t hashed, Tensor routed,
                  Tensor shared) const override;
};
}  // namespace infini::ops
