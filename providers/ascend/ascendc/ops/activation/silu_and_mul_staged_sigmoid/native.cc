#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_silu_and_mul_staged_sigmoid(
    GM_ADDR input, GM_ADDR out, int64_t n, int64_t width) {
  using namespace infini_vector;
  Math math;
  for (int64_t i = 0; i < n; ++i) {
    int64_t offset = (i / width) * width + i;
    float x = read(input, offset, 1);
    // Use the same continuous saturation threshold as the V1 GPU kernels.
    constexpr float tail = 0.0009110511944f;
    float gate = x <= -7.f ? 0.f : x >= 7.f ? 1.f : (math.sigmoid(x) - tail) / (1.f - 2.f * tail);
    write(out, i, 1, rounded(x * gate, 1) * read(input, offset + width, 1));
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/silu_and_mul_staged_sigmoid.h>
#include "aclrtlaunch_infini_silu_and_mul_staged_sigmoid.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::SiluAndMulStagedSigmoid> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.input.IsContiguous() && a.out.IsContiguous() && type(a.input) == 1)
        ? Support::Yes() : Support::No("AscendC SiluAndMulStagedSigmoid requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_silu_and_mul_staged_sigmoid(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.out), a.out.numel(), a.out.size(a.out.ndim() - 1)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
