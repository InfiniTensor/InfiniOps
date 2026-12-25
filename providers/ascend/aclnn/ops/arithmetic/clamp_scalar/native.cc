#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/clamp_scalar.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_clamp.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::ClampScalar> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    return available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend ClampScalar conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    Buffer x(c, a.input), out(c, a.out);
    x.read(c, a.input);
    auto lo = scalar(float(v.lower), ACL_FLOAT), hi = scalar(float(v.upper), ACL_FLOAT);
    submit<aclnnClampGetWorkspaceSize, aclnnClamp>(c, "Ascend Clamp", x.get(), lo.get(), hi.get(), out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
