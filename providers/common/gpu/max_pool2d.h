#pragma once
#include "typed_view.h"
#include "precision.h"
#include <infini/ops/contracts/max_pool2d.h>

namespace {
template<class T>
__global__ void compute(T x, T y, long long kh, long long kw, long long sh, long long sw,
                        long long ph, long long pw, View idx, long long dh, long long dw, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const long long h = x.sizes[x.rank - 2], w = x.sizes[x.rank - 1];
    const Size oh = y.sizes[y.rank - 2], ow = y.sizes[y.rank - 1];
    const auto top = static_cast<long long>(i / ow % oh) * sh - ph;
    const auto left = static_cast<long long>(i % ow) * sw - pw;
    const Size base = (i / oh / ow) * h * w;
    decltype(x.read(0)) best = -INFINITY;
    long long pos = -1;
    for (long long r = top; r < h && r < top + kh * dh; r += dh) {
      if (r < 0) continue;
      for (long long c = left; c < w && c < left + kw * dw; c += dw) {
        if (c < 0) continue;
        const auto value = x.read(base + r * w + c);
        if (pos < 0 || value > best || value != value) {
          best = value;
          pos = r * w + c;
        }
      }
    }
    y.write(i, best);
    if (idx.ptr) idx.at<std::int64_t>(i) = pos;
  }
}

struct Native final : PrecisionKernel<contracts::MaxPool2d> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, a.indices ? &*a.indices : nullptr);
  }
  template<class T> static void launch(const Context &ctx, const Args &a, const Attrs &v) {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        T(a.input), T(a.out), v.kernel[0], v.kernel[1],
        v.stride.empty() ? v.kernel[0] : v.stride[0], v.stride.empty() ? v.kernel[1] : v.stride[1],
        v.padding[0], v.padding[1], View(a.indices), v.dilation[0], v.dilation[1], n);
    check_launch();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.input.dtype() == DataType::kFloat64)
      launch<FP64View>(ctx, a, v);
    else if (a.input.dtype() == DataType::kFloat32 && a.out.dtype() == DataType::kFloat32)
      launch<TypedView<float>>(ctx, a, v);
    else
      launch<Floating>(ctx, a, v);
  }
};
} // namespace
