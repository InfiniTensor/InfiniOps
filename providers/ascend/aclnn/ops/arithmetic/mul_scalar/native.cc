#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/mul_scalar.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_mul.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::MulScalar> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    return a.input.dtype() != DataType::kFloat64 &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend MulScalar conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    Buffer x(c, a.input), out(c, a.out);
    x.read(c, a.input);
    auto alpha = scalar(float(v.alpha), ACL_FLOAT);
    submit<aclnnMulsGetWorkspaceSize, aclnnMuls>(c, "Ascend Muls", x.get(), alpha.get(), out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
