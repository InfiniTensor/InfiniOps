#pragma once
#include "base/dspark_concat.h"
#include "linked/torch/mars/dspark/adapt.hpp"
#include "common/dspark_workspace.h"

namespace infini::ops {
template <>
class Operator<DsparkConcat, Device::Type::kMars> final : public DsparkConcat {
 public:
  using DsparkConcat::DsparkConcat;
  void operator()(const std::vector<Tensor> parts, const int64_t axis, Tensor out) const override {
    using namespace mars::dspark::bridge;
    mars::dspark::bridge::concat(stream_, pack(parts), axis, pack(out));
  }
};
}  // namespace infini::ops
