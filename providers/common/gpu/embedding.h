#pragma once
#include "floating.h"
#include <infini/ops/contracts/embedding.h>

namespace {
__global__ void compute(View indices, View weight, View out, bool wide, bool reduced, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size width = weight.sizes[1];
    const Size j = i / width;
    // In-range indices are nonnegative, with identical signed/unsigned bits.
    const auto row = wide ? indices.at<std::uint64_t>(j) : indices.at<std::uint32_t>(j);
    if (row >= weight.sizes[0]) continue;
    const Size p = Size(row) * width + i % width;
    if (reduced) out.at<std::uint16_t>(i) = weight.at<std::uint16_t>(p);
    else out.at<std::uint32_t>(i) = weight.at<std::uint32_t>(p);
  }
}

struct Native final : FloatingKernel<contracts::Embedding> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.max_norm) return Support::No("embedding gather does not renormalize table rows");
    return domain(ctx, a, &a.input, a.input.dtype());
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.weight), View(a.out), a.input.element_size() == 8, a.out.element_size() == 2, n);
    check_launch();
  }
};
} // namespace
