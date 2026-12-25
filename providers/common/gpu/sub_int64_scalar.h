#pragma once
#include "bitwise.h"
#include <infini/ops/contracts/sub_int64_scalar.h>

namespace {
__global__ void compute(View x, View out, std::uint64_t value, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    out.at<std::uint64_t>(i) = x.at<std::uint64_t>(i) - value;
  }
}

struct Native final : BitwiseKernel<contracts::SubInt64Scalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.out), std::uint64_t(v.value), n);
    check_launch();
  }
};
} // namespace
