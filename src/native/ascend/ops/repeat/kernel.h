#pragma once

#include "aclnnop/aclnn_repeat.h"
#include "base/repeat.h"
#include "native/ascend/elementwise_aclnn_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"

namespace infini::ops {

template <>
class Operator<Repeat, Device::Type::kAscend>
    : public Repeat {
 public:
  using Repeat::Repeat;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor input,
                  const std::vector<int64_t> repeats,
                  Tensor out) const override {
    using namespace ascend::elementwise;
    ascend::qwen4::AclIntArrayGuard sizes(aclCreateIntArray(
        repeats.data(), repeats.size()));
    Run(static_cast<aclrtStream>(stream_), "aclnnRepeat",
        aclnnRepeatGetWorkspaceSize, aclnnRepeat,
        View(input),
        sizes.ptr,
        View(out));
  }
};

}  // namespace infini::ops
