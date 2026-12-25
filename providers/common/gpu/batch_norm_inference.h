#pragma once
#include "typed_view.h"
#include "precision.h"
#include <infini/ops/contracts/batch_norm_inference.h>

namespace {
// Keep the homogeneous path free of per-element storage dispatch.
using Plain = TypedView<float>;

template<class T>
__global__ void compute(T x, T y, T mean, T var, T scale, T bias, double eps, Size n, Size spatial) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size c = i / spatial % x.sizes[1];
    const double denom = sqrt(double(var.read(c)) + eps);
    const double norm = (double(x.read(i)) - mean.read(c)) / (denom == 0 ? 0.0 : denom);
    y.write(i, norm * scale.read(c, 1) + bias.read(c, 0));
  }
}

struct Native final : PrecisionKernel<contracts::BatchNormInference> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    const auto stream = static_cast<Stream>(ctx.stream);
    Size spatial = 1;
    for (Size j = 2; j < a.input.ndim(); ++j) spatial *= a.input.size(j);
    constexpr auto fp32 = DataType::kFloat32;
    if (a.input.dtype() == DataType::kFloat64) {
      compute<FP64View><<<blocks(n), 256, 0, stream>>>(
          FP64View(a.input), FP64View(a.out), FP64View(a.mean), FP64View(a.variance),
          FP64View(a.scale), FP64View(a.bias), v.epsilon, n, spatial);
    } else if (a.input.dtype() == fp32 && a.out.dtype() == fp32 &&
        a.mean.dtype() == fp32 && a.variance.dtype() == fp32 &&
        (!a.scale || a.scale->dtype() == fp32) && (!a.bias || a.bias->dtype() == fp32)) {
      compute<Plain><<<blocks(n), 256, 0, stream>>>(
          Plain(a.input), Plain(a.out), Plain(a.mean), Plain(a.variance),
          Plain(a.scale), Plain(a.bias), v.epsilon, n, spatial);
    } else {
      compute<Floating><<<blocks(n), 256, 0, stream>>>(
          Floating(a.input), Floating(a.out), Floating(a.mean), Floating(a.variance),
          Floating(a.scale), Floating(a.bias), v.epsilon, n, spatial);
    }
    check_launch();
  }
};
} // namespace
