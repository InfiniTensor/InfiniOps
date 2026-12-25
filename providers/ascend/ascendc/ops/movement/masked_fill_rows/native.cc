#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_masked_fill_rows(
    GM_ADDR ids, GM_ADDR live, GM_ADDR out, int64_t count, int64_t width, int64_t sentinel, int dtype) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i)
    write_index(out, i, dtype, get<int8_t>(live, i / width) ? index(ids, i, dtype) : sentinel);
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/masked_fill_rows.h>
#include "aclrtlaunch_infini_masked_fill_rows.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MaskedFillRows> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC MaskedFillRows requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_masked_fill_rows(1, static_cast<aclrtStream>(c.stream),
        ptr(a.ids), ptr(a.mask), ptr(a.out), a.ids.numel(), a.ids.size(1), v.fill_value, type(a.ids)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
