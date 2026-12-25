#pragma once
#include "precision.h"
#include <infini/ops/contracts/matmul.h>

namespace {
template<class V, class Real>
__global__ void compute(V x, V w, V out, Size k, Size cols, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size r = i / cols, c = i % cols;
    Real sum = 0;
    for (Size j = 0; j < k; ++j)
      sum += x.read(r * k + j) * w.read(j * cols + c);
    out.write(i, sum);
  }
}

struct Native final : PrecisionKernel<contracts::Matmul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.input.ndim() > 2 || a.other.ndim() > 2 || !a.input.size(-1) ||
        a.out.numel() > (1u << 24) / a.input.size(-1)) return Support::No("small vector and matrix operands only");
    return domain(ctx, a);
  }
  template<class V, class Real>
  static void launch(const Context &ctx, const Args &a, const Attrs &v) {
    const Size n = a.out.numel();
    if (!n) return;
    compute<V, Real><<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        V(a.input), V(a.other), V(a.out), a.input.size(-1),
        a.other.ndim() == 1 ? 1 : a.other.size(-1), n);
    check_launch();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.input.dtype() == DataType::kFloat64) launch<FP64View, double>(ctx, a, v);
    else launch<Floating, float>(ctx, a, v);
  }
};
} // namespace
