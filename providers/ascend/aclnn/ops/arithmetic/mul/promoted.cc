#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/mul.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_mul.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Mul> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return a.out.dtype() == DataType::kFloat16 &&
           available(c, {&a.input, &a.other, &a.out})
        ? Support::Yes() : Support::No("Ascend Mul conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer input(c, a.input), other(c, a.other), out(c, a.out);
    input.read(c, a.input);
    other.read(c, a.other);
    submit<aclnnMulGetWorkspaceSize, aclnnMul>(c, "Ascend Mul", input.get(), other.get(), out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
