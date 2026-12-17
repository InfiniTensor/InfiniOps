#pragma once
#include "base/dspark_advance.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkAdvance, Device::Type::kMars> final
    : public DsparkAdvance {
 public:
  using DsparkAdvance::DsparkAdvance;
  void operator()(const Tensor anchor, const Tensor start,
                  const Tensor positions, const int64_t noise, Tensor query,
                  Tensor pos, Tensor draft_pos) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::advance(stream_, pack(anchor), pack(start),
                                  pack(positions), noise, pack(query),
                                  pack(pos), pack(draft_pos));
  }
};
}  // namespace infini::ops
