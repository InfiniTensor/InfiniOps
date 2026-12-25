#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/cast_accumulate.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_add.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::CastAccumulate> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    return available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend CastAccumulate conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    Buffer x(c, a.input), acc(c, a.out);
    x.read(c, a.input);
    acc.read(c, a.out);
    auto one = scalar(1.0f, ACL_FLOAT);
    submit<aclnnInplaceAddGetWorkspaceSize, aclnnInplaceAdd>(c, "Ascend InplaceAdd", acc.get(), x.get(), one.get());
    acc.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
