#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_resize_bilinear2d(
    GM_ADDR input, GM_ADDR out, int64_t count, int64_t channels, int64_t ih, int64_t iw,
    int64_t oh, int64_t ow, int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    float sy, float sx, int aligned) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i) {
    int64_t img = i / (oh * ow);
    int64_t base = img / channels * s0 + (img % channels) * s1;
    float row = float(i / ow % oh), col = float(i % ow);
    float y = aligned ? sy * row : sy * (row + 0.5f) - 0.5f;
    float x = aligned ? sx * col : sx * (col + 0.5f) - 0.5f;
    y = y < 0 ? 0.f : y > float(ih - 1) ? float(ih - 1) : y;
    x = x < 0 ? 0.f : x > float(iw - 1) ? float(iw - 1) : x;
    int64_t r0 = int64_t(y), c0 = int64_t(x);
    int64_t r1 = r0 + 1 < ih ? r0 + 1 : r0, c1 = c0 + 1 < iw ? c0 + 1 : c0;
    float fy = y - float(r0), fx = x - float(c0);
    float a = f64::to_float(get<uint64_t>(input, base + r0 * s2 + c0 * s3)) * (1.f - fx) +
              f64::to_float(get<uint64_t>(input, base + r0 * s2 + c1 * s3)) * fx;
    float b = f64::to_float(get<uint64_t>(input, base + r1 * s2 + c0 * s3)) * (1.f - fx) +
              f64::to_float(get<uint64_t>(input, base + r1 * s2 + c1 * s3)) * fx;
    put<uint64_t>(out, i, f64::from_float(a * (1.f - fy) + b * fy));
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/resize_bilinear2d.h>
#include "aclrtlaunch_infini_storage_resize_bilinear2d.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::ResizeBilinear2d> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!wide(a.input)) return Support::No("domain.dtype: input must use FP64");
    if (!a.out.IsContiguous()) return Support::No("domain.layout: out must be contiguous");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto &s = a.input.strides();
    auto scale = [&](int axis, const auto &factor) {
      double i = a.input.size(axis), o = a.out.size(axis);
      if (v.align_corners) return o > 1 ? (i - 1) / (o - 1) : 0.;
      return factor ? 1. / *factor : i / o;
    };
    check(aclrtlaunch_infini_storage_resize_bilinear2d(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.out), a.out.numel(), a.input.size(1), a.input.size(2), a.input.size(3),
        a.out.size(2), a.out.size(3), s[0], s[1], s[2], s[3], scale(2, v.scales_h),
        scale(3, v.scales_w), v.align_corners));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
