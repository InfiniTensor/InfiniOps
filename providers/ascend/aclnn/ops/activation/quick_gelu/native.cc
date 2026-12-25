#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/quick_gelu.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_sigmoid.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::QuickGelu> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    return available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend QuickGelu conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    Buffer x(c, a.input), scaled(c, a.input), gate(c, a.input), out(c, a.out);
    x.read(c, a.input);
    auto alpha = scalar(1.702f, ACL_FLOAT);
    submit<aclnnMulsGetWorkspaceSize, aclnnMuls>(c, "Ascend Muls", x.get(), alpha.get(), scaled.get());
    submit<aclnnSigmoidGetWorkspaceSize, aclnnSigmoid>(c, "Ascend Sigmoid", scaled.get(), gate.get());
    submit<aclnnMulGetWorkspaceSize, aclnnMul>(c, "Ascend Mul", x.get(), gate.get(), out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
