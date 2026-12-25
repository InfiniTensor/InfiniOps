#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/cast.h>
#include "../../reduced.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Cast> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return a.input.dtype() == DataType::kFloat32 && low(a.out.dtype()) &&
           (!a.out.IsContiguous() || !a.input.IsContiguous() || a.input.shape() != a.out.shape()) &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend Cast conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer x(c, Shape{std::int64_t(a.input.numel())}, ACL_FLOAT);
    x.read(c, a.input);
    x.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
