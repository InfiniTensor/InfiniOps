#pragma once
#include "floating.h"
#include <infini/ops/contracts/gemm_accumulate.h>

namespace {
__global__ void compute(Floating x, Floating w, Floating y, Size m, Size cols, Size k,
                        bool ta, bool tb, float alpha, float beta, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size batch = i / cols / m, r = i / cols % m, c = i % cols;
    const Size left = x.count == m * k ? 0 : batch * m * k;
    const Size right = w.count == k * cols ? 0 : batch * k * cols;
    float sum = 0;
    if (alpha != 0) {
      for (Size j = 0; j < k; ++j)
        sum += x.read(left + (ta ? j * m + r : r * k + j)) *
               w.read(right + (tb ? c * k + j : j * cols + c));
      sum *= alpha;
    }
    if (beta != 0) sum += beta * y.read(i);
    y.write(i, sum);
  }
}

struct Native final : FloatingKernel<contracts::GemmAccumulate> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.y.numel() > (1u << 24) / a.a.size(v.trans_a ? -2 : -1))
      return Support::No("small GEMM products only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.y.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.a), Floating(a.b), Floating(a.y), a.y.size(-2), a.y.size(-1),
        a.a.size(v.trans_a ? -2 : -1), v.trans_a, v.trans_b, v.alpha, v.beta, n);
    check_launch();
  }
};
} // namespace
