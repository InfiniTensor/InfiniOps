#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/flip_axis.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_flip.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::FlipAxis> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return a.input.dtype() == DataType::kInt32 &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend FlipAxis conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer x(c, a.input, ACL_INT32), y(c, a.out, ACL_INT32);
    x.read(c, a.input);
    auto dims = axes({v.axis});
    submit<aclnnFlipGetWorkspaceSize, aclnnFlip>(c, "Ascend Flip", x.get(), dims.get(), y.get());
    y.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
