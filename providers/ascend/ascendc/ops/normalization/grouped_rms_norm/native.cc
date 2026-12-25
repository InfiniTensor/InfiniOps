#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_grouped_rms_norm(
    GM_ADDR x, GM_ADDR w, GM_ADDR y, int64_t size, int64_t width, int64_t group,
    float eps, int dtype) {
  using namespace infini_vector;
  Math math;
  for (int64_t pos = 0; pos < size; pos += group) {
    float sum = 0.f;
    for (int64_t j = 0; j < group; ++j) {
      float v = read(x, pos + j, dtype);
      sum += v * v;
    }
    float inv = 1.f / math.sqrt(sum / float(group) + eps);
    for (int64_t j = 0; j < group; ++j)
      write(y, pos + j, dtype, read(x, pos + j, dtype) * inv * read(w, pos % width + j, dtype));
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/grouped_rms_norm.h>
#include "aclrtlaunch_infini_grouped_rms_norm.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::GroupedRmsNorm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC GroupedRmsNorm requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_grouped_rms_norm(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.weight), ptr(a.out), a.input.numel(), a.input.size(-1),
        v.group_size, float(v.eps), type(a.input)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
