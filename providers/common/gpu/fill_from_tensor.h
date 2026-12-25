#pragma once
#include "bitwise.h"
#include <infini/ops/contracts/fill_from_tensor.h>

namespace {
__global__ void compute(View value, View out, Size bytes, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    copy_bits(value, 0, out, i, bytes);
  }
}

struct Native final : BitwiseKernel<contracts::FillFromTensor> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.value), View(a.out), a.out.element_size(), n);
    check_launch();
  }
};
} // namespace
