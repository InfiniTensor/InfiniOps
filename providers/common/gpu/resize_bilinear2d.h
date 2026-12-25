#pragma once
#include "precision.h"
#include <infini/ops/contracts/resize_bilinear2d.h>

namespace {
template<class V, class Real>
__global__ void compute(V x, V out, bool align, Real sy, Real sx, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size w = x.sizes[3], h = x.sizes[2], ow = out.sizes[3], oh = out.sizes[2];
    const Size col = i % ow, row = i / ow % oh, base = i / ow / oh * h * w;
    const Real u = align ? sx * col : sx * (col + .5f) - .5f;
    const Real v = align ? sy * row : sy * (row + .5f) - .5f;
    const Real px = fmin(fmax(Real(0), u), Real(w - 1));
    const Real py = fmin(fmax(Real(0), v), Real(h - 1));
    const Size left = Size(px) < w ? Size(px) : w - 1, right = left + (left + 1 < w);
    const Size top = Size(py) < h ? Size(py) : h - 1, bottom = top + (top + 1 < h);
    const Real dx = px - left, dy = py - top;
    const Real a = (1 - dx) * x.read(base + top * w + left) + dx * x.read(base + top * w + right);
    const Real b = (1 - dx) * x.read(base + bottom * w + left) + dx * x.read(base + bottom * w + right);
    out.write(i, (1 - dy) * a + dy * b);
  }
}

struct Native final : PrecisionKernel<contracts::ResizeBilinear2d> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  template<class V, class Real>
  static void launch(const Context &ctx, const Args &a, const Attrs &v) {
    const Size n = a.out.numel();
    if (!n) return;
    const auto scale = [&](Size d, const std::optional<double> &factor) -> Real {
      const auto src = a.input.size(d), dst = a.out.size(d);
      if (v.align_corners) return dst == 1 ? 0.f : Real(src - 1) / Real(dst - 1);
      return factor ? Real(1.0 / *factor) : Real(src) / Real(dst);
    };
    compute<V, Real><<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        V(a.input), V(a.out), v.align_corners,
        scale(2, v.scales_h), scale(3, v.scales_w), n);
    check_launch();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.input.dtype() == DataType::kFloat64) launch<FP64View, double>(ctx, a, v);
    else launch<Floating, float>(ctx, a, v);
  }
};
} // namespace
