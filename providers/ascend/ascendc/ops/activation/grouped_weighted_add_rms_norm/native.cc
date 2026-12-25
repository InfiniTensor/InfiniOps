#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_grouped_weighted_add_rms_norm(
    GM_ADDR x, GM_ADDR block, GM_ADDR injection, GM_ADDR combined, int64_t count,
    int64_t width, int64_t groups, int dtype, GM_ADDR weights, GM_ADDR normed, float eps) {
  using namespace infini_vector;
  Math math;
  for (int64_t i = 0; i < count; ++i) {
    float gate = read(injection, i, dtype);
    float sum = 0.f;
    for (int64_t j = 0; j < width; ++j) {
      float delta = rounded(read(block, i / groups * width + j, dtype) * gate, dtype);
      float value = rounded(read(x, i * width + j, dtype) + delta, dtype);
      write(combined, i * width + j, dtype, value);
      sum += value * value;
    }
    float inv = 1.f / math.sqrt(sum / float(width) + eps);
    for (int64_t j = 0; j < width; ++j) {
      int64_t pos = i * width + j;
      write(normed, pos, dtype, read(combined, pos, dtype) * inv * read(weights, i % groups * width + j, dtype));
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/grouped_weighted_add_rms_norm.h>
#include "aclrtlaunch_infini_grouped_weighted_add_rms_norm.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::GroupedWeightedAddRmsNorm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC GroupedWeightedAddRmsNorm requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_grouped_weighted_add_rms_norm(1, static_cast<aclrtStream>(c.stream),
        ptr(a.residual), ptr(a.block_output), ptr(a.injection_weight), ptr(a.combined),
        a.injection_weight.numel(), v.hidden_size, v.groups, type(a.residual),
        ptr(a.weight), ptr(a.normed), v.eps));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
