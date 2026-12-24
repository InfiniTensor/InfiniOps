#pragma once

#include "aclnnop/aclnn_clamp.h"
#include "base/clamp_min.h"
#include "native/ascend/elementwise_aclnn_.h"

namespace infini::ops {

template <>
class Operator<ClampMin, Device::Type::kAscend> : public ClampMin {
 public:
  using ClampMin::ClampMin;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor input,
                  const double min,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnClampMin", aclnnClampMinGetWorkspaceSize,
        aclnnClampMin, View(input), Scalar(min), View(out));
  }

  void operator()(const Tensor input,
                  const Tensor min,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnClampMinTensor", aclnnClampMinTensorGetWorkspaceSize,
        aclnnClampMinTensor, View(input), View(min), View(out));
  }

  void operator()(Tensor input,
                  const Tensor min) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnInplaceClampMinTensor", aclnnInplaceClampMinTensorGetWorkspaceSize,
        aclnnInplaceClampMinTensor, View(input), View(min));
  }
};

}  // namespace infini::ops
