#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_matmul(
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
#include <infini/ops/contracts/matmul.h>
#include "aclrtlaunch_infini_storage_matmul.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Matmul> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.out)) return Support::No("domain.dtype: out must use FP64");
    if (!all_dense({&a.input, &a.other, &a.out}))
      return Support::No("domain.layout: requires dense tensor arguments");
    if (a.input.ndim() < 2) return Support::No("domain.shape: input requires rank >= 2");
    if (a.other.ndim() < 2) return Support::No("domain.shape: other requires rank >= 2");
    if (a.out.ndim() > 3) return Support::No("domain.shape: out requires rank <= 3");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const int ta = 0, tb = 0;
    auto stride = [](const Tensor &t) { return t.ndim() == 3 && t.size(0) != 1 ? t.strides()[0] : 0; };
    check(aclrtlaunch_infini_storage_matmul(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.other), ptr(a.out), a.out.ndim() == 2 ? 1 : a.out.size(0),
        a.out.size(-2), a.out.size(-1), a.input.size(ta ? -2 : -1),
        stride(a.input), stride(a.other), ta, tb, bits64(1.)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
