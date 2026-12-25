#pragma once
#include "floating.h"
#include <infini/ops/contracts/per_channel_quant_i8.h>

namespace {
__global__ void compute(Floating x, View packed, View scale, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size width = x.sizes[1], base = i * width;
    float peak = 0;
    for (Size j = 0; j < width; ++j) peak = fmaxf(peak, fabsf(x.read(base + j)));
    const float s = fmaxf(peak / 127.f, 1e-8f);
    scale.at(i) = s;
    const float inverse = 1.f / s;
    for (Size j = 0; j < width; ++j) {
      const float v = x.read(base + j) * inverse;
      packed.at<std::int8_t>(base + j) = std::int8_t(fminf(127.f, fmaxf(-127.f, roundf(v))));
    }
  }
}

struct Native final : FloatingKernel<contracts::PerChannelQuantI8> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, &a.packed, DataType::kInt8);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.x.size(0);
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.x), View(a.packed), View(a.scale), n);
    check_launch();
  }
};
} // namespace
