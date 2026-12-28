#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_mul_scalar(
    GM_ADDR x, GM_ADDR y, int64_t n, uint64_t alpha) {
  using namespace infini_vector;
  for (int64_t i = 0; i < n; ++i)
    put<uint64_t>(y, i, f64::mul(get<uint64_t>(x, i), alpha));
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/mul_scalar.h>
#include "aclrtlaunch_infini_storage_mul_scalar.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MulScalar> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.out)) return Support::No("domain.dtype: out must use FP64");
    if (!dense(a.input)) return Support::No("domain.layout: input must be dense");
    if (!dense(a.out)) return Support::No("domain.layout: out must be dense");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_mul_scalar(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.out), a.out.numel(), bits64(v.alpha)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
