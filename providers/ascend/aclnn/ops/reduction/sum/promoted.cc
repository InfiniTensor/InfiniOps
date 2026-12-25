#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/sum.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_reduce_sum.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Sum> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.out.dtype()) && v.dim && !v.dim->empty() && a.out.ndim() &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend Sum conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer input(c, a.input), out(c, a.out);
    input.read(c, a.input);
    auto dim = axes(*v.dim);
    submit<aclnnReduceSumGetWorkspaceSize, aclnnReduceSum>(c, "Ascend ReduceSum", input.get(), dim.get(), v.keepdim, ACL_FLOAT, out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
