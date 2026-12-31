#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_rms_norm(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y, int64_t count, int64_t width, float eps) {
  using namespace infini_vector;
  Math math;
  for (int64_t start = 0; start < count; start += width) {
    float sum = 0;
    for (int64_t j = 0; j < width; ++j) {
      float value = f64::to_float(get<uint64_t>(x, start + j));
      sum += value * value;
    }
    float inv = 1.f / math.sqrt(sum / float(width) + eps);
    for (int64_t j = 0; j < width; ++j) {
      float value = f64::to_float(get<uint64_t>(x, start + j));
      float gamma = f64::to_float(get<uint64_t>(weight, j));
      put<uint64_t>(y, start + j, f64::from_float(value * inv * gamma));
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/rms_norm.h>
#include "aclrtlaunch_infini_storage_rms_norm.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::RmsNorm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.out)) return Support::No("domain.dtype: out must use FP64");
    if (!wide(a.weight)) return Support::No("domain.dtype: weight must use FP64");
    if (!all_dense({&a.input, &a.weight, &a.out}))
      return Support::No("domain.layout: requires dense tensor arguments");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_rms_norm(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.weight), ptr(a.out), a.out.numel(), a.out.size(-1), v.eps));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
