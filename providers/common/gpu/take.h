#pragma once
#include "logical.h"
#include <infini/ops/contracts/take.h>

namespace {
__global__ void compute(View x, View indices, View y, Size n, Size bytes) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    auto index = indices.at<std::int64_t>(i);
    if (index < 0) index += static_cast<std::int64_t>(x.count);
    if (index < 0 || Size(index) >= x.count) continue;
    const auto *src = static_cast<const char *>(x.ptr) + x.offset(Size(index)) * bytes;
    auto *dst = static_cast<char *>(y.ptr) + y.offset(i) * bytes;
    for (Size j = 0; j < bytes; ++j) dst[j] = src[j];
  }
}

struct Native final : Logical<contracts::Take> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.input.numel() > Size(INT64_MAX)) return Support::No("index does not fit int64");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.index), View(a.out), n, a.input.element_size());
    check_launch();
  }
};
} // namespace
