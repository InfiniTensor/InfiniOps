#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/avg_pool2d.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_avgpool2d.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::AvgPool2d> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.input.dtype()) && v.divisor_override.value_or(1) > 0 &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend AvgPool2d conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    auto image = [](const Tensor &t) {
      Shape s(t.shape().begin(), t.shape().end());
      if (s.size() == 3) s.insert(s.begin(), 1);
      return s;
    };
    Buffer x(c, image(a.input), ACL_FLOAT, ACL_FORMAT_NCHW);
    Buffer y(c, image(a.out), ACL_FLOAT, ACL_FORMAT_NCHW);
    x.read(c, a.input);
    auto kernel = axes(v.kernel), stride = axes(v.stride.empty() ? v.kernel : v.stride);
    auto pad = axes(v.padding);
    submit<aclnnAvgPool2dGetWorkspaceSize, aclnnAvgPool2d>(c, "Ascend AvgPool2d", x.get(), kernel.get(), stride.get(), pad.get(),
        v.ceil_mode, v.count_include_pad, v.divisor_override.value_or(0), std::int8_t(0), y.get());
    y.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
