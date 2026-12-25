#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_softmax_backward(
    GM_ADDR dy, GM_ADDR y, GM_ADDR dx, int64_t count, int64_t width) {
  using namespace infini_vector;
  for (int64_t offset = 0; offset < count; offset += width) {
    uint64_t dot = 0;
    for (int64_t i = offset; i < offset + width; ++i)
      dot = f64::add(dot, f64::mul(get<uint64_t>(dy, i), get<uint64_t>(y, i)));
    for (int64_t i = offset; i < offset + width; ++i)
      put<uint64_t>(dx, i, f64::mul(get<uint64_t>(y, i), f64::sub(get<uint64_t>(dy, i), dot)));
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/softmax_backward.h>
#include "aclrtlaunch_infini_storage_softmax_backward.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::SoftmaxBackward> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (wide(a.output) && all_dense({&a.output, &a.grad_output, &a.grad_input}) &&
                        (v.dim == -1 || v.dim == int64_t(a.output.ndim()) - 1))
        ? Support::Yes() : Support::No("AscendC SoftmaxBackward requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_softmax_backward(1, static_cast<aclrtStream>(c.stream),
        ptr(a.grad_output), ptr(a.output), ptr(a.grad_input), a.output.numel(), a.output.size(-1)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
