#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/addmm.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_fill_scalar.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Addmm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.out.dtype()) && (v.alpha == 0 || !a.input.size(1)) && a.bias.shape() == a.out.shape() &&
           available(c, {&a.bias, &a.out})
        ? Support::Yes() : Support::No("Ascend Addmm conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    // A missing product must not read either matrix. Only the bias
    // contributes, and beta zero must also ignore its contents.
    Buffer out(c, a.out);
    if (v.beta == 0) {
      auto zero = scalar(0.0f, ACL_FLOAT);
      submit<aclnnInplaceFillScalarGetWorkspaceSize, aclnnInplaceFillScalar>(c, "Ascend InplaceFillScalar", out.get(), zero.get());
    } else {
      Buffer bias(c, a.bias);
      bias.read(c, a.bias);
      auto beta = scalar(v.beta, ACL_FLOAT);
      submit<aclnnMulsGetWorkspaceSize, aclnnMuls>(c, "Ascend Muls", bias.get(), beta.get(), out.get());
    }
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
