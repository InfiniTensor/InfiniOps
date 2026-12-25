#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/gelu.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_gelu_v2.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Gelu> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.out.dtype()) &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend Gelu conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer input(c, a.input), out(c, a.out);
    input.read(c, a.input);
    submit<aclnnGeluV2GetWorkspaceSize, aclnnGeluV2>(c, "Ascend GeluV2", input.get(), std::int64_t(v.tanh_approximation), out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
