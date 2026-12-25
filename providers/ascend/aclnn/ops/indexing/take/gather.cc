#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/take.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_gather_nd.h>
#include <aclnnop/aclnn_clamp.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Take> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.input.dtype()) &&
           available(c, {&a.input, &a.index, &a.out})
        ? Support::Yes() : Support::No("Ascend Take conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto count = std::int64_t(a.input.numel());
    const auto n = std::int64_t(a.out.numel());
    Buffer x(c, Shape{count}, dtype(a.input)), y(c, Shape{n}, dtype(a.out));
    Buffer index(c, Shape{n, 1}, ACL_INT64), safe(c, Shape{n, 1}, ACL_INT64);
    auto lo = scalar(-count, ACL_INT64), hi = scalar(count - 1, ACL_INT64);
    x.read(c, a.input);
    index.read(c, a.index);
    submit<aclnnClampGetWorkspaceSize, aclnnClamp>(c, "Ascend Clamp", index.get(), lo.get(), hi.get(), safe.get());
    submit<aclnnGatherNdGetWorkspaceSize, aclnnGatherNd>(c, "Ascend GatherNd", x.get(), safe.get(), true, y.get());
    y.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
