#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/rms_norm_residual_fp32.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_rms_norm.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::RmsNormResidualFp32> {
  static Support supports(const Context &c, const Args &a, const Attrs &) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    return available(c, {&a.input, &a.residual, &a.weight, a.post_residual ? &*a.post_residual : nullptr,
                         &a.out, &a.residual_out})
        ? Support::Yes() : Support::No("Ascend FP32 residual RMSNorm requires bounded tensors and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    Buffer sum(c, a.input), addend(c, a.residual), weight(c, a.weight), result(c, a.out);
    Buffer rstd(c, Shape{std::int64_t(a.input.size(0)), 1});
    sum.read(c, a.input);
    auto one = scalar(1.0f, ACL_FLOAT);
    auto accumulate = [&](const Tensor &t) {
      addend.read(c, t);
      submit<aclnnInplaceAddGetWorkspaceSize, aclnnInplaceAdd>(
          c, "Ascend FP32 residual add", sum.get(), addend.get(), one.get());
    };
    accumulate(a.residual);
    if (a.post_residual) accumulate(*a.post_residual);
    weight.read(c, a.weight);
    // Normalization and the second output consume the same unrounded sum.
    submit<aclnnRmsNormGetWorkspaceSize, aclnnRmsNorm>(c, "Ascend FP32 residual RMSNorm",
        sum.get(), weight.get(), v.eps, result.get(), rstd.get());
    sum.write(c, a.residual_out);
    result.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
