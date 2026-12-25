#pragma once
#include "floating.h"
#include <infini/ops/contracts/grouped_rms_norm.h>

namespace {
__global__ void compute(Floating x, Floating weight, Floating out, Size group, Size width, float eps, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size start = i * group;
    float sum = 0;
    for (Size j = 0; j < group; ++j) {
      const float v = x.read(start + j);
      sum += v * v;
    }
    const float inv = 1.f / sqrtf(sum / float(group) + eps);
    for (Size j = 0; j < group; ++j)
      out.write(start + j, (x.read(start + j) * inv) * weight.read((start + j) % width));
  }
}

struct Native final : FloatingKernel<contracts::GroupedRmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.group_size <= 0 || v.group_size > 16384) return Support::No("bounded RMS group only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.input.numel() / v.group_size;
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.weight), Floating(a.out), v.group_size, a.input.size(-1), float(v.eps), n);
    check_launch();
  }
};
} // namespace
