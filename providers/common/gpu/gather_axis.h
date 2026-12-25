#pragma once
#include "bitwise.h"
#include <infini/ops/contracts/gather_axis.h>

namespace {
__global__ void compute(View x, View ids, View out, Size inner, Size extent, bool wide, Size bytes, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size index = i / inner % ids.count;
    auto id = wide ? ids.at<std::int64_t>(index) : std::int64_t(ids.at<std::int32_t>(index));
    if (id < 0) id += std::int64_t(extent);
    if (id < 0 || Size(id) >= extent) continue;
    const Size outer = i / inner / ids.count;
    copy_bits(x, (outer * extent + Size(id)) * inner + i % inner, out, i, bytes);
  }
}

struct Native final : BitwiseKernel<contracts::GatherAxis> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.input.ndim() || a.input.size(v.axis) > Size(INT64_MAX))
      return Support::No("gather extent must fit int64");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    const Size axis = v.axis < 0 ? v.axis + a.input.ndim() : v.axis;
    Size inner = 1;
    for (Size d = axis + 1; d < a.input.ndim(); ++d) inner *= a.input.size(d);
    compute<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.indices), View(a.out), inner, a.input.size(axis),
        a.indices.element_size() == 8, a.out.element_size(), n);
    check_launch();
  }
};
} // namespace
