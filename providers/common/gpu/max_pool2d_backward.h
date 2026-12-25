#pragma once
#include "view.h"
#include <infini/ops/contracts/max_pool2d_backward.h>

namespace {
__global__ void compute(View dy, View index, View dx, Size in_plane, Size out_plane, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size start = i / in_plane * out_plane;
    float sum = 0;
    for (Size j = start; j < start + out_plane; ++j)
      if (index.at<std::int64_t>(j) == static_cast<std::int64_t>(i % in_plane))
        sum += dy.at(j);
    dx.at(i) = sum;
  }
}

struct Native final : Strided<contracts::MaxPool2dBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const Size window_count = a.grad_out.size(-2) * a.grad_out.size(-1);
    if (!window_count || a.grad_input.numel() > (1u << 24) / window_count)
      return Support::No("deterministic gather exceeds reduction budget");
    return domain(ctx, a, &a.indices, DataType::kInt64);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.grad_input.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.grad_out), View(a.indices), View(a.grad_input),
        a.input.size(-2) * a.input.size(-1), a.grad_out.size(-2) * a.grad_out.size(-1), n);
    check_launch();
  }
};
} // namespace
