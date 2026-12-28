#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_batch_norm_inference(
    GM_ADDR x, GM_ADDR mean, GM_ADDR var, GM_ADDR scale, GM_ADDR bias,
    GM_ADDR y, int64_t count, int64_t channels, int64_t spatial, uint64_t eps) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i) {
    int64_t c = i / spatial % channels;
    uint64_t denom = f64::root(f64::add(get<uint64_t>(var, c), eps));
    uint64_t diff = f64::sub(get<uint64_t>(x, i), get<uint64_t>(mean, c));
    uint64_t z = f64::divide(diff, denom);
    if (scale) z = f64::mul(z, get<uint64_t>(scale, c));
    if (bias) z = f64::add(z, get<uint64_t>(bias, c));
    put<uint64_t>(y, i, z);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/batch_norm_inference.h>
#include "aclrtlaunch_infini_storage_batch_norm_inference.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::BatchNormInference> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.out)) return Support::No("domain.dtype: out must use FP64");
    if (!all_dense({&a.input, &a.mean, &a.variance, &a.out,
                        a.scale ? &*a.scale : nullptr, a.bias ? &*a.bias : nullptr}))
      return Support::No("domain.layout: requires dense tensor arguments");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    int64_t spatial = 1;
    for (std::size_t i = 2; i < a.out.ndim(); ++i) spatial *= a.out.size(i);
    check(aclrtlaunch_infini_storage_batch_norm_inference(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.mean), ptr(a.variance), a.scale ? ptr(*a.scale) : nullptr,
        a.bias ? ptr(*a.bias) : nullptr, ptr(a.out), a.out.numel(), a.out.size(1), spatial, bits64(v.epsilon)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
