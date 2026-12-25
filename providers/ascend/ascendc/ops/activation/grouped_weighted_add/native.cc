#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_grouped_weighted_add(
    GM_ADDR x, GM_ADDR block, GM_ADDR injection, GM_ADDR combined, int64_t count,
    int64_t width, int64_t groups, int dtype) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i) {
    float gate = read(injection, i, dtype);
    float sum = 0.f;
    for (int64_t j = 0; j < width; ++j) {
      float delta = rounded(read(block, i / groups * width + j, dtype) * gate, dtype);
      float value = rounded(read(x, i * width + j, dtype) + delta, dtype);
      write(combined, i * width + j, dtype, value);
      sum += value * value;
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/grouped_weighted_add.h>
#include "aclrtlaunch_infini_grouped_weighted_add.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::GroupedWeightedAdd> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC GroupedWeightedAdd requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_grouped_weighted_add(1, static_cast<aclrtStream>(c.stream),
        ptr(a.residual), ptr(a.block_output), ptr(a.injection_weight), ptr(a.out),
        a.injection_weight.numel(), v.hidden_size, v.groups, type(a.residual)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
