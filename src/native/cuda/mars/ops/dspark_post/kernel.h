#pragma once
#include "base/dspark_post.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkPost, Device::Type::kMars> final : public DsparkPost {
 public:
  using DsparkPost::DsparkPost;
  void operator()(const Tensor x, const Tensor alpha, const Tensor beta,
                  const Tensor residual, Tensor hidden) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::post(stream_, pack(x), pack(alpha), pack(beta),
                               pack(residual), pack(hidden));
  }
};
}  // namespace infini::ops
