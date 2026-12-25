#pragma once
#include "precision.h"
#include <infini/ops/contracts/silu_and_mul.h>

namespace {
template<class V, class Real>
__global__ void compute(V x, V out, Size width, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size pos = (i / width) * (2 * width) + i % width;
    const Real gate = x.read(pos);
    const Real activated = gate / (1.f + exp(-gate));
    out.write(i, activated * x.read(pos + width));
  }
}

struct Native final : PrecisionKernel<contracts::SiluAndMul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  template<class V, class Real>
  static void launch(const Context &ctx, const Args &a, const Attrs &v) {
    const Size n = a.out.numel();
    if (!n) return;
    compute<V, Real><<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        V(a.input), V(a.out), a.out.size(-1), n);
    check_launch();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.input.dtype() == DataType::kFloat64) launch<FP64View, double>(ctx, a, v);
    else launch<Floating, float>(ctx, a, v);
  }
};
} // namespace
