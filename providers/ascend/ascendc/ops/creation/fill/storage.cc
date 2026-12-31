#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_fill(
    GM_ADDR y, int64_t count, int bytes, uint64_t bits) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i) store_word(y, i, bytes, bits);
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/fill.h>
#include "aclrtlaunch_infini_storage_fill.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Fill> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!integral(a.out)) return Support::No("domain.dtype: output requires integer storage");
    if (!dense(a.out)) return Support::No("domain.layout: out must be dense");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_fill(1, static_cast<aclrtStream>(c.stream),
        ptr(a.out), a.out.numel(), a.out.element_size(),
        v.value < 0 ? uint64_t(int64_t(v.value)) : uint64_t(v.value)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
