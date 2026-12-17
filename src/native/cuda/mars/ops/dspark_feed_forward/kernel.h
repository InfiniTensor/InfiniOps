#pragma once
#include "base/dspark_feed_forward.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkFeedForward, Device::Type::kMars> final
    : public DsparkFeedForward {
 public:
  using DsparkFeedForward::DsparkFeedForward;
  void operator()(const Tensor x, const Tensor ids, const Tensor gate,
                  const Tensor route, const Tensor up, const Tensor up_scale,
                  const Tensor down, const Tensor down_scale,
                  const Tensor shared_up, const Tensor shared_us,
                  const Tensor shared_down, const Tensor shared_ds,
                  const int64_t hashed, Tensor routed,
                  Tensor shared) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::feed_forward(
        stream_, pack(x), pack(ids), pack(gate), pack(route), pack(up),
        pack(up_scale), pack(down), pack(down_scale), pack(shared_up),
        pack(shared_us), pack(shared_down), pack(shared_ds), hashed,
        pack(routed), pack(shared));
  }
};
}  // namespace infini::ops
