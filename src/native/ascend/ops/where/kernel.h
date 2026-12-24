#pragma once

#include "aclnnop/aclnn_s_where.h"
#include "base/where.h"
#include "native/ascend/elementwise_aclnn_.h"

namespace infini::ops {

template <>
class Operator<Where, Device::Type::kAscend> : public Where {
 public:
  using Where::Where;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor condition,
                  const Tensor input,
                  const Tensor other,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    auto stream = static_cast<aclrtStream>(stream_);
    Run(stream, "aclnnSWhere", aclnnSWhereGetWorkspaceSize,
        aclnnSWhere, View(condition), View(input), View(other), View(out));
  }
};

}  // namespace infini::ops
