#pragma once
#include "floating.h"
#include <infini/ops/contracts/hc_combine_weighted.h>

namespace {
__global__ void compute(Floating hyper, Floating block, Floating injection, Floating out, Size width, Size groups, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size group = i / width;
    const Size pos = group / groups * width + i % width;
    out.write(i, hyper.read(i) + out.rounded(block.read(pos) * injection.read(group)));
  }
}

struct Native final : FloatingKernel<contracts::HcCombineWeighted> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.hyper_input), Floating(a.block_output), Floating(a.injection_weight),
        Floating(a.out), v.hidden_size, v.hc_count, n);
    check_launch();
  }
};
} // namespace
