#pragma once
#include "base/dspark_commit.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkCommit, Device::Type::kMars> final : public DsparkCommit {
 public:
  using DsparkCommit::DsparkCommit;
  void operator()(const Tensor verified, const Tensor count, Tensor token,
                  Tensor start) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::commit(stream_, pack(verified), pack(count),
                                 pack(token), pack(start));
  }
};
}  // namespace infini::ops
