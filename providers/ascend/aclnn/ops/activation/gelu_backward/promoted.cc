#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/gelu_backward.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_gelu_backward_v2.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::GeluBackward> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return low(a.grad_input.dtype()) &&
           available(c, {&a.grad_output, &a.input, &a.grad_input})
        ? Support::Yes() : Support::No("Ascend GeluBackward conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    Buffer grad_output(c, a.grad_output), input(c, a.input), grad_input(c, a.grad_input);
    grad_output.read(c, a.grad_output);
    input.read(c, a.input);
    char exact[] = "none", tanh[] = "tanh";
    submit<aclnnGeluBackwardV2GetWorkspaceSize, aclnnGeluBackwardV2>(c, "Ascend GeluBackwardV2", grad_output.get(), input.get(), v.tanh_approximation ? tanh : exact, grad_input.get());
    grad_input.write(c, a.grad_input);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
