#pragma once
#include "base/dspark_update.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkUpdate, Device::Type::kMars> final : public DsparkUpdate {
 public:
  using DsparkUpdate::DsparkUpdate;
  void operator()(const Tensor features, const Tensor pos, const Tensor table,
                  const std::vector<Tensor> weights,
                  const std::vector<Tensor> accepted,
                  const std::vector<Tensor> windows) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::update(stream_, pack(features), pack(pos),
                                 pack(table), pack(weights), pack(accepted),
                                 pack(windows));
  }
};
}  // namespace infini::ops
