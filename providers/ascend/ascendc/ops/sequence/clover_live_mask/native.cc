#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_clover_live_mask(
    GM_ADDR ids, GM_ADDR previous, GM_ADDR live, int64_t n, int64_t mask, int refresh, int dtype) {
  using namespace infini_vector;
  for (int64_t i = 0; i < n; ++i) {
    int64_t current = index(ids, i, dtype);
    int64_t prior = index(previous, i, dtype);
    put<int8_t>(live, i, refresh || current == mask || prior == mask);
    write_index(previous, i, dtype, current);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/clover_live_mask.h>
#include "aclrtlaunch_infini_clover_live_mask.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::CloverLiveMask> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC CloverLiveMask requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_clover_live_mask(1, static_cast<aclrtStream>(c.stream),
        ptr(a.ids), ptr(a.previous), ptr(a.live), a.ids.numel(), v.mask_id, v.refresh, type(a.ids)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
