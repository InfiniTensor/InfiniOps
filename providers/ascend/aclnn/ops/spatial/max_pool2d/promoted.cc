#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/max_pool2d.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_max_pool2d_with_indices.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::MaxPool2d> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.input.dtype()) && v.dilation[0] == 1 && v.dilation[1] == 1 &&
           available(c, {&a.input, &a.out, a.indices ? &*a.indices : nullptr})
        ? Support::Yes() : Support::No("Ascend MaxPool2d conversion requires supported views and stream scratch");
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
    auto dilation = axes(v.dilation);
    Buffer indices(c, image(a.out), ACL_INT64, ACL_FORMAT_NCHW);
    submit<aclnnMaxPool2dWithIndicesGetWorkspaceSize, aclnnMaxPool2dWithIndices>(c, "Ascend MaxPool2dWithIndices", x.get(), kernel.get(), stride.get(),
        pad.get(), dilation.get(), v.ceil_mode, y.get(), indices.get());
    y.write(c, a.out);
    if (a.indices) indices.write(c, *a.indices);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
