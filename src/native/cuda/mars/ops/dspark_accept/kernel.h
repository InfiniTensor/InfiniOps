#pragma once
#include "base/dspark_accept.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkAccept, Device::Type::kMars> final : public DsparkAccept {
 public:
  using DsparkAccept::DsparkAccept;
  void operator()(const Tensor candidate, const Tensor verified,
                  Tensor count) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::accept(stream_, pack(candidate), pack(verified),
                                 pack(count));
  }
};
}  // namespace infini::ops
