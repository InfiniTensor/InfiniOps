#pragma once

#include "aclnnop/aclnn_abs.h"
#include "base/abs.h"
#include "native/ascend/elementwise_aclnn_.h"

namespace infini::ops {

template <>
class Operator<Abs, Device::Type::kAscend> : public Abs {
 public:
  using Abs::Abs;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor input,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnAbs", aclnnAbsGetWorkspaceSize,
        aclnnAbs, View(input), View(out));
  }
};

}  // namespace infini::ops
