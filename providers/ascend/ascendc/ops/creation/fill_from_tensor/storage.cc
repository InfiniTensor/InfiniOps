#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_fill_from_tensor(
    GM_ADDR value, GM_ADDR y, int64_t count, int bytes) {
  using namespace infini_vector;
  if (!count) return;
  uint64_t bits = load_word(value, 0, bytes);
  for (int64_t i = 0; i < count; ++i) store_word(y, i, bytes, bits);
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/fill_from_tensor.h>
#include "aclrtlaunch_infini_storage_fill_from_tensor.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::FillFromTensor> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!dense(a.out)) return Support::No("domain.layout: out must be dense");
    if (!dense(a.value)) return Support::No("domain.layout: value must be dense");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_fill_from_tensor(1, static_cast<aclrtStream>(c.stream),
        ptr(a.value), ptr(a.out), a.out.numel(), a.out.element_size()));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
