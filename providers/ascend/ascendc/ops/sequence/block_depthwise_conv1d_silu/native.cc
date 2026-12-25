#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_block_depthwise_conv1d_silu(
    GM_ADDR input, GM_ADDR state, GM_ADDR slots, GM_ADDR left, GM_ADDR right, GM_ADDR valid,
    GM_ADDR out, int64_t tokens, int64_t width, int64_t block, int64_t pool, int64_t past, int64_t future, int dtype, int it) {
  using namespace infini_vector;
  Math math;
  for (int64_t t = 0; t < tokens; ++t) {
    int64_t slot = index(slots, t / block, it);
    for (int64_t ch = 0; ch < width; ++ch) {
      float value = 0;
      if (slot >= 0 && slot < pool && get<int8_t>(valid, t)) {
        for (int64_t j = -past; j <= future; ++j) {
          int64_t p = t % block + j;
          float x = p < 0 ? read(state, (slot * width + ch) * past + p + past, dtype)
                         : p < block && get<int8_t>(valid, t + j) ? read(input, (t + j) * width + ch, dtype) : 0.f;
          value += x * (j > 0 ? read(right, ch * future + j - 1, dtype) : read(left, ch * (past + 1) + j + past, dtype));
        }
        value *= math.sigmoid(value);
      }
      write(out, t * width + ch, dtype, value);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/block_depthwise_conv1d_silu.h>
#include "aclrtlaunch_infini_block_depthwise_conv1d_silu.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::BlockDepthwiseConv1dSilu> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.input.IsContiguous() && a.state.IsContiguous() && a.indices.IsContiguous() &&
                        a.weight.IsContiguous() && a.right_weight.IsContiguous() &&
                        a.valid.IsContiguous() && a.out.IsContiguous())
        ? Support::Yes() : Support::No("AscendC BlockDepthwiseConv1dSilu requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_block_depthwise_conv1d_silu(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.state), ptr(a.indices), ptr(a.weight), ptr(a.right_weight), ptr(a.valid),
        ptr(a.out), a.input.size(0), a.input.size(1), v.block_size, a.state.size(0),
        a.state.size(2), a.right_weight.size(2), type(a.input), type(a.indices)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
