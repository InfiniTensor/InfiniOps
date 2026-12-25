#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_update_sliding_window(
    GM_ADDR hist, GM_ADDR ids, GM_ADDR init, GM_ADDR dest, int64_t count,
    int64_t length, int64_t width, int64_t pool, int it, int ot) {
  using namespace infini_vector;
  for (int64_t r = 0; r < count; ++r) {
    int64_t src = index(init, r, it), dst = index(dest, r, ot);
    if (src < 0 || dst < 0 || src >= pool || dst >= pool) continue;
    for (int64_t i = 0; i < width; ++i) {
      int64_t p = i + length - width;
      put<int64_t>(hist, dst * width + i, p < 0 ? get<int64_t>(hist, src * width + i + length)
                                               : get<int64_t>(ids, r * length + p));
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/update_sliding_window.h>
#include "aclrtlaunch_infini_update_sliding_window.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::UpdateSlidingWindow> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC UpdateSlidingWindow requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_update_sliding_window(1, static_cast<aclrtStream>(c.stream),
        ptr(a.history), ptr(a.ids), ptr(a.init_indices), ptr(a.final_indices),
        a.init_indices.numel(), v.sequence, a.history.size(1), a.history.size(0),
        type(a.init_indices), type(a.final_indices)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
