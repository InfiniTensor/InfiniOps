#pragma once
#include "floating.h"
#include <infini/ops/contracts/mul.h>

namespace {
__global__ void compute(Floating x, Floating other, Floating out, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    Size left = 0, right = 0, ls = 1, rs = 1, rest = i;
    for (Size j = 0; j < out.rank; ++j) {
      const Size extent = out.sizes[out.rank - 1 - j];
      const Size c = rest % extent;
      rest /= extent;
      if (j < x.rank && x.sizes[x.rank - 1 - j] > 1) {
        left += c * ls;
        ls *= extent;
      }
      if (j < other.rank && other.sizes[other.rank - 1 - j] > 1) {
        right += c * rs;
        rs *= extent;
      }
    }
    out.write(i, x.read(left) * other.read(right));
  }
}

struct Native final : FloatingKernel<contracts::Mul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.other), Floating(a.out), n);
    check_launch();
  }
};
} // namespace
