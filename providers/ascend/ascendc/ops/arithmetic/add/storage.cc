#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_add(
    GM_ADDR x, GM_ADDR other, GM_ADDR y, int64_t count, int64_t nx, int64_t ny, int bytes, int fp64, uint64_t scale) {
  using namespace infini_vector;
  // Unsigned arithmetic computes all representable signed/unsigned results
  // exactly modulo the element width, without C++ signed overflow.
  for (int64_t i = 0; i < count; ++i) {
    uint64_t left = load_word(x, nx == 1 ? 0 : i, bytes);
    uint64_t right = load_word(other, ny == 1 ? 0 : i, bytes);
    store_word(y, i, bytes, fp64 ? f64::add(left, f64::mul(scale, right)) : left + scale * right);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/add.h>
#include "aclrtlaunch_infini_storage_add.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Add> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!raw_storage(a.out)) return Support::No("domain.dtype: out requires integer or FP64 storage");
    if (!all_dense({&a.input, &a.other, &a.out}))
      return Support::No("domain.layout: requires dense tensor arguments");
    if (a.input.numel() != 1 && a.input.numel() != a.out.numel())
      return Support::No("domain.shape: input requires scalar or elementwise broadcasting");
    if (a.other.numel() != 1 && a.other.numel() != a.out.numel())
      return Support::No("domain.shape: other requires scalar or elementwise broadcasting");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_add(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.other), ptr(a.out), a.out.numel(), a.input.numel(), a.other.numel(),
        a.out.element_size(), wide(a.out), wide(a.out) ? bits64(v.alpha) : uint64_t(int64_t(v.alpha))));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
