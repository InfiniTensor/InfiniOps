#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/threshold_backward.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_threshold_backward.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::ThresholdBackward> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.out.dtype()) &&
           available(c, {&a.input, &a.other, &a.out})
        ? Support::Yes() : Support::No("Ascend ThresholdBackward conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer input(c, a.input), other(c, a.other), out(c, a.out);
    input.read(c, a.input);
    other.read(c, a.other);
    auto threshold = scalar(v.threshold, ACL_DOUBLE);
    submit<aclnnThresholdBackwardGetWorkspaceSize, aclnnThresholdBackward>(c, "Ascend ThresholdBackward", input.get(), other.get(), threshold.get(), out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
