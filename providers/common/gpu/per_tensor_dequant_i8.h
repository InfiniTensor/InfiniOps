#pragma once
#include "floating.h"
#include <infini/ops/contracts/per_tensor_dequant_i8.h>

namespace {
__global__ void compute(Floating x, View packed, View scale, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    x.write(i, float(packed.at<std::int8_t>(i)) * scale.at(0));
  }
}

struct Native final : FloatingKernel<contracts::PerTensorDequantI8> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, &a.packed, DataType::kInt8);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.x.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.x), View(a.packed), View(a.scale), n);
    check_launch();
  }
};
} // namespace
