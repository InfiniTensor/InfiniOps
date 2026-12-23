#pragma once
#include "base/dspark_embed.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkEmbed, Device::Type::kMars> final : public DsparkEmbed {
 public:
  using DsparkEmbed::DsparkEmbed;
  void operator()(const Tensor ids, const Tensor weight,
                  Tensor hidden) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::embed(stream_, pack(ids), pack(weight), pack(hidden));
  }
};
}  // namespace infini::ops
