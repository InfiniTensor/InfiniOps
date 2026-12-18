#pragma once
#include "base/dspark_tail.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkTail, Device::Type::kMars> final : public DsparkTail {
 public:
  using DsparkTail::DsparkTail;
  void operator()(const Tensor x, const int64_t batch, const int64_t length,
                  Tensor features) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::tail(stream_, pack(x), batch, length, pack(features));
  }
};
}  // namespace infini::ops
