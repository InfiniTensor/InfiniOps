#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/relu.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_relu.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Relu> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.out.dtype()) &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend Relu conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer input(c, a.input), out(c, a.out);
    input.read(c, a.input);
    submit<aclnnReluGetWorkspaceSize, aclnnRelu>(c, "Ascend Relu", input.get(), out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
