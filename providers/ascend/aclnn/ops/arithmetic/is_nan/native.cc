#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/is_nan.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_ne_tensor.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::IsNan> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    return available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend IsNan conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    Buffer x(c, a.input), mask(c, a.out, ACL_BOOL);
    x.read(c, a.input);
    submit<aclnnNeTensorGetWorkspaceSize, aclnnNeTensor>(c, "Ascend NeTensor", x.get(), x.get(), mask.get());
    ascend::aclnn::transfer_view(c, a.out, mask.data(), true);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
