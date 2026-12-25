#pragma once
#include "logical.h"
#include <infini/ops/contracts/i8_gemm.h>
namespace {
__global__ void scaled(View a, View b, Floating sa, Floating sb, Floating bias, Floating c) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < c.count; i += gridDim.x * blockDim.x) {
    const Size m = i / c.sizes[1], n = i % c.sizes[1];
    int sum = 0;
    for (Size k = 0; k < a.sizes[1]; ++k)
      sum += int(a.at<signed char>(m * a.sizes[1] + k)) * b.at<signed char>(k * b.sizes[1] + n);
    c.write(i, float(sum) * (sa.read(m) * sb.read(n)) + bias.read(i));
  }
}
struct Native final : Logical<contracts::I8Gemm> {
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    scaled<<<blocks(a.c.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.a), View(a.b), Floating(a.a_scale), Floating(a.b_scale), Floating(a.bias), Floating(a.c));
    check_launch();
  }
};
} // namespace
