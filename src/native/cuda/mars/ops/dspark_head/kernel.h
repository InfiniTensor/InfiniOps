#pragma once
#include "base/dspark_head.h"
#include "common/dspark_workspace.h"
#include "linked/torch/mars/dspark/adapt.hpp"

namespace infini::ops {
template <>
class Operator<DsparkHead, Device::Type::kMars> final : public DsparkHead {
 public:
  using DsparkHead::DsparkHead;
  void operator()(const Tensor x, const Tensor fn, const Tensor scale,
                  const Tensor base, const Tensor norm, const Tensor weight,
                  const int64_t batch, const int64_t length,
                  const int64_t prefill, Tensor logits) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::head(stream_, pack(x), pack(fn), pack(scale),
                               pack(base), pack(norm), pack(weight), batch,
                               length, prefill, pack(logits));
  }
};
}  // namespace infini::ops
