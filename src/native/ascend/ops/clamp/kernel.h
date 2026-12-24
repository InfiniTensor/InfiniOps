#pragma once

#include "aclnnop/aclnn_clamp.h"
#include "base/clamp.h"
#include "native/ascend/elementwise_aclnn_.h"

namespace infini::ops {

template <>
class Operator<Clamp, Device::Type::kAscend> : public Clamp {
 public:
  using Clamp::Clamp;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor input,
                  const std::optional<double> min,
                  const std::optional<double> max,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnClamp", aclnnClampGetWorkspaceSize,
        aclnnClamp, View(input), Scalar(min), Scalar(max), View(out));
  }

  void operator()(const Tensor input,
                  const std::optional<Tensor> min,
                  const std::optional<Tensor> max,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnClampTensor", aclnnClampTensorGetWorkspaceSize,
        aclnnClampTensor, View(input), View(min), View(max), View(out));
  }
};

}  // namespace infini::ops
