#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_ple_paged_depthwise_conv1d(
    GM_ADDR x, GM_ADDR w, GM_ADDR state, GM_ADDR init, GM_ADDR dest, GM_ADDR y,
    int64_t batch, int64_t length, int64_t channels, int64_t kernel, int64_t dilation,
    int64_t pool, int dtype, int it, int ot) {
  using namespace infini_vector;
  int64_t width = (kernel - 1) * dilation;
  for (int64_t r = 0; r < batch; ++r) {
    int64_t src = index(init, r, it), dst = index(dest, r, ot);
    if (src < 0 || dst < 0 || src >= pool || dst >= pool) continue;
    for (int64_t ch = 0; ch < channels; ++ch) {
      int64_t base = (src * channels + ch) * width;
      for (int64_t t = 0; t < length; ++t) {
        float sum = 0;
        for (int64_t j = 0; j < kernel; ++j) {
          int64_t pos = t + j * dilation - width;
          float value = pos < 0 ? read(state, base + width + pos, dtype)
                                : read(x, (r * length + pos) * channels + ch, dtype);
          sum += value * read(w, ch * kernel + j, dtype);
        }
        write(y, (r * length + t) * channels + ch, dtype, sum);
      }
      for (int64_t j = 0; j < width; ++j) {
        int64_t pos = j + length - width;
        float value = pos < 0 ? read(state, base + width + pos, dtype)
                              : read(x, (r * length + pos) * channels + ch, dtype);
        write(state, (dst * channels + ch) * width + j, dtype, value);
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/ple_paged_depthwise_conv1d.h>
#include "aclrtlaunch_infini_ple_paged_depthwise_conv1d.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::PlePagedDepthwiseConv1d> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC PlePagedDepthwiseConv1d requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_ple_paged_depthwise_conv1d(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.weight), ptr(a.state), ptr(a.init_indices), ptr(a.final_indices), ptr(a.out),
        a.input.size(0), a.input.size(1), a.input.size(2), a.weight.size(2), v.dilation,
        a.state.size(0), type(a.input), type(a.init_indices), type(a.final_indices)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
