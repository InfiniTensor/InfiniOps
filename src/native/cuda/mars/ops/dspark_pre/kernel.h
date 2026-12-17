#pragma once
#include "base/dspark_pre.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkPre, Device::Type::kMars> final : public DsparkPre {
 public:
  using DsparkPre::DsparkPre;
  void operator()(const Tensor x, const Tensor fn, const Tensor scale,
                  const Tensor base, const Tensor norm, Tensor hidden,
                  Tensor alpha, Tensor beta) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::pre(stream_, pack(x), pack(fn), pack(scale),
                              pack(base), pack(norm), pack(hidden), pack(alpha),
                              pack(beta));
  }
};
}  // namespace infini::ops
