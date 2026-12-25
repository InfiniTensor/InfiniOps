#pragma once
#include "view.h"
#include <infini/ops/contracts/batch_norm_training.h>

namespace {
__global__ void compute(View x, View y, View rm, View rv, View scale, View bias, View saved, View inv,
                        double momentum, double eps, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size spatial = x.sizes[2] * x.sizes[3], count = x.sizes[0] * spatial;
    double mean = 0, m2 = 0;
    for (Size j = 0; j < count; ++j) {
      const Size pos = (j / spatial * n + i) * spatial + j % spatial;
      const double value = x.at(pos), delta = value - mean;
      mean += delta / double(j + 1);
      m2 += delta * (value - mean);
    }
    const double r = 1.0 / sqrt(m2 / count + eps);
    rm.at(i) = float((1 - momentum) * rm.at(i) + momentum * mean);
    rv.at(i) = float((1 - momentum) * rv.at(i) + momentum * m2 / (count - 1));
    saved.at(i) = float(mean);
    inv.at(i) = float(r);
    for (Size j = 0; j < count; ++j) {
      const Size pos = (j / spatial * n + i) * spatial + j % spatial;
      y.at(pos) = float((x.at(pos) - mean) * r * scale.get(i, 1) + bias.get(i, 0));
    }
  }
}

struct Native final : Strided<contracts::BatchNormTraining> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.input.size(1) || a.input.numel() / a.input.size(1) <= 1 || a.input.numel() / a.input.size(1) > 65536)
      return Support::No("channel sample count must be in [2,65536]");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.input.size(1);
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.out), View(a.running_mean), View(a.running_variance), View(a.weight),
        View(a.bias), View(a.saved_mean), View(a.saved_invstd), v.momentum, v.epsilon, n);
    check_launch();
  }
};
} // namespace
