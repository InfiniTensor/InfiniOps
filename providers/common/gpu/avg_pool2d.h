#pragma once
#include "precision.h"
#include <infini/ops/contracts/avg_pool2d.h>

namespace {
template<class V, class Real>
__global__ void compute(V x, V y, long long kh, long long kw, long long sh, long long sw,
                        long long ph, long long pw, bool include, long long divisor, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const long long h = x.sizes[x.rank - 2], w = x.sizes[x.rank - 1];
    const Size oh = y.sizes[y.rank - 2], ow = y.sizes[y.rank - 1];
    const auto top = static_cast<long long>(i / ow % oh) * sh - ph;
    const auto left = static_cast<long long>(i % ow) * sw - pw;
    const Size base = (i / oh / ow) * h * w;
    Real sum = 0;
    long long count = 0;
    for (auto r = top; r < h + ph && r < top + kh; ++r)
      for (auto c = left; c < w + pw && c < left + kw; ++c) {
        const bool inside = r >= 0 && r < h && c >= 0 && c < w;
        if (inside) sum += x.read(base + r * w + c);
        if (include || inside) ++count;
      }
    y.write(i, sum / Real(divisor ? divisor : count));
  }
}

struct Native final : PrecisionKernel<contracts::AvgPool2d> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  template<class V, class Real>
  static void launch(const Context &ctx, const Args &a, const Attrs &v) {
    const Size n = a.out.numel();
    if (!n) return;
    compute<V, Real><<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        V(a.input), V(a.out), v.kernel[0], v.kernel[1],
        v.stride.empty() ? v.kernel[0] : v.stride[0], v.stride.empty() ? v.kernel[1] : v.stride[1],
        v.padding[0], v.padding[1], v.count_include_pad, v.divisor_override.value_or(0), n);
    check_launch();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.input.dtype() == DataType::kFloat64) launch<FP64View, double>(ctx, a, v);
    else launch<Floating, float>(ctx, a, v);
  }
};
} // namespace
