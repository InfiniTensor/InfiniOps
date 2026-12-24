#pragma once

#include "aclnnop/aclnn_ge_scalar.h"
#include "aclnnop/aclnn_ge_tensor.h"
#include "base/ge.h"
#include "native/ascend/elementwise_aclnn_.h"

namespace infini::ops {

template <>
class Operator<Ge, Device::Type::kAscend> : public Ge {
 public:
  using Ge::Ge;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor input,
                  const double other,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnGeScalar", aclnnGeScalarGetWorkspaceSize,
        aclnnGeScalar, View(input), Scalar(other), View(out));
  }

  void operator()(const Tensor input,
                  const Tensor other,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnGeTensor", aclnnGeTensorGetWorkspaceSize,
        aclnnGeTensor, View(input), View(other), View(out));
  }

  void operator()(Tensor input,
                  const double other) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnInplaceGeScalar", aclnnInplaceGeScalarGetWorkspaceSize,
        aclnnInplaceGeScalar, View(input), Scalar(other));
  }

  void operator()(Tensor input,
                  const Tensor other) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnInplaceGeTensor", aclnnInplaceGeTensorGetWorkspaceSize,
        aclnnInplaceGeTensor, View(input), View(other));
  }
};

}  // namespace infini::ops
