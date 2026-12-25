#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/softmax_backward.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_softmax_backward.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::SoftmaxBackward> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.grad_input.dtype()) &&
           available(c, {&a.grad_output, &a.output, &a.grad_input})
        ? Support::Yes() : Support::No("Ascend SoftmaxBackward conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer grad_output(c, a.grad_output), output(c, a.output), grad_input(c, a.grad_input);
    grad_output.read(c, a.grad_output);
    output.read(c, a.output);
    const auto dim = v.dim < 0 ? v.dim + std::int64_t(a.output.ndim()) : v.dim;
    submit<aclnnSoftmaxBackwardGetWorkspaceSize, aclnnSoftmaxBackward>(c, "Ascend SoftmaxBackward", grad_output.get(), output.get(), dim, grad_input.get());
    grad_input.write(c, a.grad_input);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
