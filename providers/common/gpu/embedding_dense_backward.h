#pragma once
#include "floating.h"
#include <infini/ops/contracts/embedding_dense_backward.h>

namespace {
__global__ void compute(Floating grad, View indices, Floating out, bool wide, std::int64_t padding, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size cols = out.sizes[1], row = i / cols;
    float sum = 0.f;
    if (padding < 0 || row != Size(padding)) {
      for (Size j = 0; j < indices.count; ++j) {
        const auto index = wide ? indices.at<std::int64_t>(j) : indices.at<std::int32_t>(j);
        if (index >= 0 && Size(index) == row) sum += grad.read(j * cols + i % cols);
      }
    }
    out.write(i, sum);
  }
}

struct Native final : FloatingKernel<contracts::EmbeddingDenseBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.scale_grad_by_freq || (a.indices.numel() && a.grad_weight.numel() > (1u << 24) / a.indices.numel()))
      return Support::No("small unscaled embedding gradients only");
    return domain(ctx, a, &a.indices, a.indices.dtype());
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.grad_weight.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.grad_output), View(a.indices), Floating(a.grad_weight), a.indices.element_size() == 8, v.padding_idx, n);
    check_launch();
  }
};
} // namespace
