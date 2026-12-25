#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/row_l2_normalize.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_reduce_sum.h>
#include <aclnnop/aclnn_sqrt.h>
#include <aclnnop/aclnn_clamp.h>
#include <aclnnop/aclnn_div.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::RowL2Normalize> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    return (a.input.dtype() == DataType::kFloat32 || low(a.input.dtype())) &&
           available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend RowL2Normalize conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    Buffer x(c, a.input), squared(c, a.input), y(c, a.out);
    Shape rows{std::int64_t(a.input.size(0)), 1};
    Buffer sums(c, rows), norms(c, rows), denominator(c, rows);
    auto axis = axes({1});
    auto epsilon = scalar(float(v.eps), ACL_FLOAT);
    x.read(c, a.input);
    submit<aclnnMulGetWorkspaceSize, aclnnMul>(c, "Ascend Mul", x.get(), x.get(), squared.get());
    submit<aclnnReduceSumGetWorkspaceSize, aclnnReduceSum>(c, "Ascend ReduceSum", squared.get(), axis.get(), true, ACL_FLOAT, sums.get());
    submit<aclnnSqrtGetWorkspaceSize, aclnnSqrt>(c, "Ascend Sqrt", sums.get(), norms.get());
    submit<aclnnClampGetWorkspaceSize, aclnnClamp>(c, "Ascend Clamp", norms.get(), epsilon.get(), nullptr, denominator.get());
    if (low(a.input.dtype())) {
      // Storage rounding is monotone, so rounding max(norm, eps) is
      // equivalent to comparing the two rounded operands. Divide in FP32.
      Buffer packed(c, rows, dtype(a.input));
      packed.convert(c, denominator);
      denominator.convert(c, packed);
    }
    submit<aclnnDivGetWorkspaceSize, aclnnDiv>(c, "Ascend Div", x.get(), denominator.get(), y.get());
    y.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
