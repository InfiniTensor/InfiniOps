#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/softmax.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_softmax.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Softmax> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    const bool widen = a.input.dtype() == DataType::kFloat32 && a.out.dtype() == DataType::kFloat64;
    return a.input.ndim() && (widen || low(a.out.dtype()) || low(a.input.dtype())) &&
           a.input.dtype() != DataType::kFloat64 &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend Softmax conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    // In particular, a double destination must never normalize a rounded
    // FP32 exponential or widen an already normalized single-precision row.
    const auto compute = a.out.dtype() == DataType::kFloat64 ? ACL_DOUBLE : ACL_FLOAT;
    Buffer x(c, a.input, compute), y(c, a.out, compute);
    if (low(a.out.dtype()) && a.input.dtype() != a.out.dtype()) {
      Buffer rounded(c, a.out, dtype(a.out));
      rounded.read(c, a.input);
      x.convert(c, rounded);
    } else {
      x.read(c, a.input);
    }
    const auto dim = v.dim < 0 ? v.dim + std::int64_t(a.input.ndim()) : v.dim;
    submit<aclnnSoftmaxGetWorkspaceSize, aclnnSoftmax>(c, "Ascend Softmax", x.get(), dim, y.get());
    y.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
