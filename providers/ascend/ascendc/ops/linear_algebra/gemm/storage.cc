#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_gemm(
    GM_ADDR a, GM_ADDR b, GM_ADDR y, int64_t batches, int64_t m, int64_t n,
    int64_t k, int64_t ba, int64_t bb, int ta, int tb, uint64_t alpha) {
  using namespace infini_vector;
  for (int64_t batch = 0; batch < batches; ++batch)
    for (int64_t i = 0; i < m; ++i)
      for (int64_t j = 0; j < n; ++j) {
        uint64_t sum = 0;
        for (int64_t r = 0; r < k; ++r) {
          uint64_t x = get<uint64_t>(a, batch * ba + (ta ? r * m + i : i * k + r));
          uint64_t z = get<uint64_t>(b, batch * bb + (tb ? j * k + r : r * n + j));
          sum = f64::add(sum, f64::mul(x, z));
        }
        put<uint64_t>(y, (batch * m + i) * n + j, f64::mul(sum, alpha));
      }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/gemm.h>
#include "aclrtlaunch_infini_storage_gemm.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Gemm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.y)) return Support::No("domain.dtype: y must use FP64");
    if (!all_dense({&a.a, &a.b, &a.y}))
      return Support::No("domain.layout: requires dense tensor arguments");
    if (a.a.ndim() < 2) return Support::No("domain.shape: a requires rank >= 2");
    if (a.b.ndim() < 2) return Support::No("domain.shape: b requires rank >= 2");
    if (a.y.ndim() > 3) return Support::No("domain.shape: y requires rank <= 3");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const int ta = v.trans_a.value_or(0), tb = v.trans_b.value_or(0);
    auto stride = [](const Tensor &t) { return t.ndim() == 3 && t.size(0) != 1 ? t.strides()[0] : 0; };
    check(aclrtlaunch_infini_storage_gemm(1, static_cast<aclrtStream>(c.stream),
        ptr(a.a), ptr(a.b), ptr(a.y), a.y.ndim() == 2 ? 1 : a.y.size(0),
        a.y.size(-2), a.y.size(-1), a.a.size(ta ? -2 : -1),
        stride(a.a), stride(a.b), ta, tb, bits64(v.alpha.value_or(1.f))));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
