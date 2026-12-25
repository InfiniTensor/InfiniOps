#pragma once
#include "precision.h"
#include <infini/ops/contracts/softmax_backward.h>

namespace {
template<class V, class Real>
__global__ void compute(V grad, V saved, V out, Size width, Size step, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size base = (i / step) * step * width + i % step;
    Real dot = 0.f;
    for (Size j = 0; j < width; ++j) {
      const Size p = base + j * step;
      dot += grad.read(p) * saved.read(p);
    }
    for (Size j = 0; j < width; ++j) {
      const Size p = base + j * step;
      out.write(p, saved.read(p) * (grad.read(p) - dot));
    }
  }
}

struct Native final : PrecisionKernel<contracts::SoftmaxBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.output.ndim() || a.output.size(v.dim) > 16384)
      return Support::No("softmax backward requires an explicit bounded axis");
    return domain(ctx, a);
  }
  template<class V, class Real>
  static void launch(const Context &ctx, const Args &a, const Attrs &v) {
    const Size n = a.output.numel() ? a.output.numel() / a.output.size(v.dim) : 0;
    if (!n) return;
    const Size axis = v.dim < 0 ? v.dim + a.output.ndim() : v.dim;
    Size step = 1;
    for (Size j = axis + 1; j < a.output.ndim(); ++j) step *= a.output.size(j);
    compute<V, Real><<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        V(a.grad_output), V(a.output), V(a.grad_input), a.output.size(axis), step, n);
    check_launch();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.output.dtype() == DataType::kFloat64) launch<FP64View, double>(ctx, a, v);
    else launch<Floating, float>(ctx, a, v);
  }
};
} // namespace
