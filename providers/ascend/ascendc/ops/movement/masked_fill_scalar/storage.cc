#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_masked_fill_scalar(
    GM_ADDR x, GM_ADDR mask, GM_ADDR y, uint64_t bits, int64_t count, int64_t period) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i)
    put<uint64_t>(y, i, get<uint8_t>(mask, i % period) ? bits : get<uint64_t>(x, i));
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/masked_fill_scalar.h>
#include "aclrtlaunch_infini_storage_masked_fill_scalar.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MaskedFillScalar> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.out)) return Support::No("domain.dtype: out must use FP64");
    if (!all_dense({&a.input, &a.mask, &a.out}))
      return Support::No("domain.layout: requires dense tensor arguments");
    if (a.input.numel() != a.out.numel())
      return Support::No("domain.shape: input must have the output element count");
    if (!(a.mask.numel() == 1 || a.mask.numel() == a.out.numel() ||
                         (a.out.ndim() && a.mask.numel() == a.out.size(-1))))
      return Support::No("domain.shape: mask must be scalar, per-element or per-row suffix");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_masked_fill_scalar(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.mask), ptr(a.out), bits64(v.value), a.out.numel(), a.mask.numel()));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
