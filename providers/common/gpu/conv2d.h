#pragma once
#include "logical.h"
#include <infini/ops/contracts/conv2d.h>
namespace {
__global__ void cross_correlation(View x, View w, View bias, View y, Size sy, Size sx,
                                  Size py, Size px, Size dy, Size dx, Size groups) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < y.count; i += blockDim.x * gridDim.x) {
    const Size col = i % y.sizes[3], row = i / y.sizes[3] % y.sizes[2];
    const Size plane = i / (y.sizes[3] * y.sizes[2]), oc = plane % w.sizes[0];
    const Size base = (plane / w.sizes[0] * groups + oc / (w.sizes[0] / groups)) * w.sizes[1];
    float sum = bias.get(oc, 0);
    for (Size c = 0; c < w.sizes[1]; ++c)
      for (Size h = 0; h < w.sizes[2]; ++h)
        for (Size j = 0; j < w.sizes[3]; ++j) {
          const Size r = row * sy + h * dy - py, s = col * sx + j * dx - px;
          if (r < x.sizes[2] && s < x.sizes[3])
            sum += x.at(((base + c) * x.sizes[2] + r) * x.sizes[3] + s) *
                   w.at(((oc * w.sizes[1] + c) * w.sizes[2] + h) * w.sizes[3] + j);
        }
    y.at(i) = sum;
  }
}
struct Native final : Logical<contracts::Conv2d> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    cross_correlation<<<blocks(a.out.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.weight), View(a.bias), View(a.out), v.stride[0], v.stride[1],
        v.padding[0], v.padding[1], v.dilation[0], v.dilation[1], v.groups);
    check_launch();
  }
};
} // namespace
