#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/silu.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_silu.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Silu> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.out.dtype()) &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend Silu conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer input(c, a.input), out(c, a.out);
    input.read(c, a.input);
    submit<aclnnSiluGetWorkspaceSize, aclnnSilu>(c, "Ascend Silu", input.get(), out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
