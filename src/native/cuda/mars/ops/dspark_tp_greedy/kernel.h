#pragma once
#include "base/dspark_tp_greedy.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkTpGreedy, Device::Type::kMars> final
    : public DsparkTpGreedy {
 public:
  using DsparkTpGreedy::DsparkTpGreedy;
  void operator()(const Tensor logits, const int64_t rank,
                  Tensor out) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::tp_greedy(
        stream_, dynamic_cast<const DsparkTpHandle&>(*handle_ptr_).comm,
        pack(logits), rank, pack(out));
  }
};
}  // namespace infini::ops
