#pragma once
#include "base/dspark_markov.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkMarkov, Device::Type::kMars> final : public DsparkMarkov {
 public:
  using DsparkMarkov::DsparkMarkov;
  void operator()(const Tensor logits, const Tensor id, const Tensor w1,
                  const Tensor w2, const int64_t step,
                  Tensor out) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::markov(stream_, pack(logits), pack(id), pack(w1),
                                 pack(w2), step, pack(out));
  }
};
}  // namespace infini::ops
