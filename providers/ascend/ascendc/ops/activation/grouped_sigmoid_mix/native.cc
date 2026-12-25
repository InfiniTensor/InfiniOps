#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_grouped_sigmoid_mix(
    GM_ADDR up,
    GM_ADDR normed, GM_ADDR logits, GM_ADDR mixed, GM_ADDR inject, int64_t rows,
    int64_t width, int64_t groups, int64_t ls, int dtype) {
  using namespace infini_vector;
  Math math;
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t j = 0; j < width; ++j) {
      float sum = 0;
      for (int64_t g = 0; g < groups; ++g) {
        int64_t pos = (r * groups + g) * width + j;
        float x = read(up, pos, dtype);
        sum += rounded(math.sigmoid(x), dtype) * read(normed, pos, dtype);
      }
      write(mixed, r * width + j, dtype, sum / float(groups));
    }
    for (int64_t g = 0; g < groups; ++g)
      write(inject, r * groups + g, dtype, 2.f * math.sigmoid(read(logits, r * ls + g, dtype)));
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/grouped_sigmoid_mix.h>
#include "aclrtlaunch_infini_grouped_sigmoid_mix.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::GroupedSigmoidMix> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.up.IsContiguous() &&
                        a.inject_logits.ndim() == 2 && a.inject_logits.strides()[1] == 1 &&
                        a.mixed_out.IsContiguous() && a.inject_out.IsContiguous() && a.normed.IsContiguous())
        ? Support::Yes() : Support::No("AscendC GroupedSigmoidMix requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_grouped_sigmoid_mix(1, static_cast<aclrtStream>(c.stream),
        ptr(a.up),
        ptr(a.normed), ptr(a.inject_logits), ptr(a.mixed_out), ptr(a.inject_out),
        a.mixed_out.numel() / v.hidden_size, v.hidden_size, v.groups, a.inject_logits.strides()[0],
        type(a.normed)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
