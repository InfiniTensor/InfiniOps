#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_write_paged_kv(
    GM_ADDR k, GM_ADDR v, GM_ADDR slots, GM_ADDR kc, GM_ADDR vc,
    int64_t count, int64_t kw, int64_t vw, int dtype) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i) {
    int64_t slot = get<int64_t>(slots, i);
    if (slot < 0) continue;
    for (int which = 0; which < 2; ++which) {
      GM_ADDR src = which ? v : k; GM_ADDR dst = which ? vc : kc;
      int64_t width = which ? vw : kw;
      for (int64_t j = 0; j < width; ++j) {
        if (dtype == 0) put<uint32_t>(dst, slot * width + j, get<uint32_t>(src, i * width + j));
        else put<uint16_t>(dst, slot * width + j, get<uint16_t>(src, i * width + j));
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/write_paged_kv.h>
#include "aclrtlaunch_infini_write_paged_kv.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::WritePagedKv> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.key.IsContiguous() && a.value.IsContiguous() && a.slot_mapping.IsContiguous() &&
                        a.key_cache.IsContiguous() && a.value_cache.IsContiguous())
        ? Support::Yes() : Support::No("AscendC WritePagedKv requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_write_paged_kv(1, static_cast<aclrtStream>(c.stream),
        ptr(a.key), ptr(a.value), ptr(a.slot_mapping), ptr(a.key_cache), ptr(a.value_cache),
        a.slot_mapping.numel(), a.key.size(1) * a.key.size(2), a.value.size(1) * a.value.size(2),
        type(a.key)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
