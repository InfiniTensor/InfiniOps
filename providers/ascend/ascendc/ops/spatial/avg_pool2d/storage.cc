#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_avg_pool2d(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices, int64_t count, int64_t ih, int64_t iw,
    int64_t oh, int64_t ow, int kh, int kw, int sh, int sw, int ph, int pw,
    int dh, int dw, int include, int64_t divisor) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i) {
    int64_t base = i / (oh * ow) * ih * iw;
    int64_t top = (i / ow % oh) * sh - ph, left = (i % ow) * sw - pw;
    uint64_t result = 0;
    int64_t n = 0;
    for (int64_t r = 0; r < kh; ++r)
      for (int64_t c = 0; c < kw; ++c) {
        int64_t row = top + r * dh, col = left + c * dw;
        if (row < 0 || row >= ih || col < 0 || col >= iw) {
          if (include && row < ih + ph && col < iw + pw) ++n;
          continue;
        }
        int64_t pos = row * iw + col;
        uint64_t z = get<uint64_t>(x, base + pos);
        result = f64::add(result, z);
        ++n;
      }
    result = f64::divide(result, f64::integer(divisor ? divisor : n));
    put<uint64_t>(y, i, result);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/avg_pool2d.h>
#include "aclrtlaunch_infini_storage_avg_pool2d.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::AvgPool2d> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.out)) return Support::No("domain.dtype: out must use FP64");
    if (!dense(a.input)) return Support::No("domain.layout: input must be dense");
    if (!dense(a.out)) return Support::No("domain.layout: out must be dense");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto &stride = v.stride.empty() ? v.kernel : v.stride;
    check(aclrtlaunch_infini_storage_avg_pool2d(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.out), nullptr, a.out.numel(),
        a.input.size(-2), a.input.size(-1), a.out.size(-2), a.out.size(-1),
        v.kernel[0], v.kernel[1], stride[0], stride[1], v.padding[0], v.padding[1],
        1, 1, v.count_include_pad, v.divisor_override.value_or(0)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
