#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/batch_norm_inference.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_sub.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_sqrt.h>
#include <aclnnop/aclnn_div.h>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::BatchNormInference> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.input.dtype()) &&
           (v.epsilon == 0 || (v.epsilon >= std::numeric_limits<float>::min() &&
                              v.epsilon <= std::numeric_limits<float>::max())) &&
           available(c, {&a.input, &a.mean, &a.variance, &a.out,
                         a.scale ? &*a.scale : nullptr, a.bias ? &*a.bias : nullptr})
        ? Support::Yes() : Support::No("Ascend BatchNorm requires reduced data and FP32 epsilon");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto batch = std::int64_t(a.input.size(0)), channels = std::int64_t(a.input.size(1));
    Shape shape{batch, channels, std::int64_t(a.input.numel()) / batch / channels};
    Shape stats{1, channels, 1};
    Buffer x(c, shape), y(c, shape), p(c, stats), sigma(c, stats);
    auto one = scalar(1.0f, ACL_FLOAT), epsilon = scalar(float(v.epsilon), ACL_FLOAT);
    x.read(c, a.input);
    p.read(c, a.mean);
    submit<aclnnSubGetWorkspaceSize, aclnnSub>(c, "center input", x.get(), p.get(), one.get(), y.get());
    p.read(c, a.variance);
    submit<aclnnInplaceAddsGetWorkspaceSize, aclnnInplaceAdds>(
        c, "variance plus epsilon", p.get(), epsilon.get(), one.get());
    submit<aclnnSqrtGetWorkspaceSize, aclnnSqrt>(c, "standard deviation", p.get(), sigma.get());
    submit<aclnnDivGetWorkspaceSize, aclnnDiv>(c, "normalize", y.get(), sigma.get(), x.get());
    if (a.scale) {
      p.read(c, *a.scale);
      submit<aclnnInplaceMulGetWorkspaceSize, aclnnInplaceMul>(c, "scale", x.get(), p.get());
    }
    if (a.bias) {
      p.read(c, *a.bias);
      submit<aclnnInplaceAddGetWorkspaceSize, aclnnInplaceAdd>(c, "shift", x.get(), p.get(), one.get());
    }
    x.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
