#pragma once

#include "aclnnop/aclnn_masked_fill_scalar.h"
#include "aclnnop/aclnn_masked_fill_tensor.h"
#include "aclnnop/aclnn_copy.h"
#include "base/masked_fill.h"
#include "native/ascend/elementwise_aclnn_.h"

namespace infini::ops {

template <>
class Operator<MaskedFill, Device::Type::kAscend> : public MaskedFill {
 public:
  using MaskedFill::MaskedFill;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor input,
                  const Tensor mask,
                  const double value,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    if (input.data() != out.data())
      Run(stream, "aclnnInplaceCopy", aclnnInplaceCopyGetWorkspaceSize,
          aclnnInplaceCopy, View(out), View(input));
    Run(stream, "aclnnInplaceMaskedFillScalar", aclnnInplaceMaskedFillScalarGetWorkspaceSize,
        aclnnInplaceMaskedFillScalar, View(out), View(mask), Scalar(value));
  }

  void operator()(const Tensor input,
                  const Tensor mask,
                  const Tensor value,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    if (input.data() != out.data())
      Run(stream, "aclnnInplaceCopy", aclnnInplaceCopyGetWorkspaceSize,
          aclnnInplaceCopy, View(out), View(input));
    Run(stream, "aclnnInplaceMaskedFillTensor", aclnnInplaceMaskedFillTensorGetWorkspaceSize,
        aclnnInplaceMaskedFillTensor, View(out), View(mask), View(value));
  }
};

}  // namespace infini::ops
