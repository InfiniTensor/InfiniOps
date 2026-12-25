#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_masked_update_rows(
    GM_ADDR fresh, GM_ADDR live, GM_ADDR cache, GM_ADDR out, int64_t count, int64_t width, int dtype) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i) {
    bool update = get<int8_t>(live, i / width) != 0;
    GM_ADDR source = update ? fresh : cache;
    if (dtype == 0) {
      uint32_t bits = get<uint32_t>(source, i);
      if (update) put<uint32_t>(cache, i, bits);
      put<uint32_t>(out, i, bits);
    } else {
      uint16_t bits = get<uint16_t>(source, i);
      if (update) put<uint16_t>(cache, i, bits);
      put<uint16_t>(out, i, bits);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/masked_update_rows.h>
#include "aclrtlaunch_infini_masked_update_rows.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MaskedUpdateRows> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.fresh.ndim() == 2)
        ? Support::Yes() : Support::No("AscendC MaskedUpdateRows requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_masked_update_rows(1, static_cast<aclrtStream>(c.stream),
        ptr(a.fresh), ptr(a.mask), ptr(a.cache), ptr(a.out), a.fresh.numel(), a.fresh.size(1), type(a.fresh)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
