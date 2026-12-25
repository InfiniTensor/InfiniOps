#pragma once
#include "marlin.h"
#include <infini/ops/contracts/w4_marlin_gemm.h>

namespace {
__global__ void multiply(Floating a, View packed, Floating scales, Floating out,
                         View zeros, View ids, View perm, Floating bias, Size group, float alpha) {
  const Size k = a.sizes[1], n = out.sizes[1];
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < out.count; i += gridDim.x * blockDim.x) {
    const Size col = i % n;
    float sum = 0;
    for (Size j = 0; j < k; ++j) {
      const Size src = perm.ptr ? Size(perm.at<int>(j)) : j;
      const Size g = ids.ptr ? Size(ids.at<int>(j)) : j / group;
      if (src >= k || g >= scales.sizes[0]) continue;
      const int q = nibble(packed, marlin::weight(j, col, n));
      const int z = zeros.ptr ? nibble(zeros, g * n + marlin::zero(col)) : 8;
      sum += a.read(i / n * k + src) * (q - z) * scales.read(g * n + marlin::scale(col, group >= k));
    }
    out.write(i, out.rounded(sum) * alpha + bias.read(col));
  }
}
struct Native final : Marlin<contracts::W4MarlinGemm> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    multiply<<<blocks(a.out.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.a), View(a.packed_weight), Floating(a.scales), Floating(a.out),
        View(a.zeros), View(a.g_idx), View(a.perm), Floating(a.bias),
        v.group_size == -1 ? a.a.size(1) : Size(v.group_size), v.alpha);
    check_launch();
  }
};
} // namespace
