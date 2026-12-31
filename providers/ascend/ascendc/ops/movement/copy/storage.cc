#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_copy(
    GM_ADDR x, GM_ADDR y, int64_t count, int64_t period, int bytes) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i)
    store_word(y, i, bytes, load_word(x, i % period, bytes));
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/copy.h>
#include "aclrtlaunch_infini_storage_copy.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Copy> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!raw_storage(a.input)) return Support::No("domain.dtype: input requires integer or FP64 storage");
    if (!dense(a.input)) return Support::No("domain.layout: input must be dense");
    if (!dense(a.out)) return Support::No("domain.layout: out must be dense");
    if (a.input.numel() != a.out.numel() && a.input.numel() != 1)
      return Support::No("domain.shape: input requires scalar or elementwise broadcasting");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_copy(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.out), a.out.numel(), a.input.numel(), a.input.element_size()));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
