#pragma once
#include "base/dspark_increment.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkIncrement, Device::Type::kMars> final
    : public DsparkIncrement {
 public:
  using DsparkIncrement::DsparkIncrement;
  void operator()(const Tensor delta, Tensor start) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::increment(stream_, pack(delta), pack(start));
  }
};
}  // namespace infini::ops
