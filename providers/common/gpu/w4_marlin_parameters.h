#pragma once
#include "marlin.h"
#include <infini/ops/contracts/w4_marlin_parameters.h>

namespace {
__global__ void rearrange(View scales, View out, View zeros, View packed, bool single) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < scales.count; i += blockDim.x * gridDim.x) {
    const Size col = i % scales.sizes[1], base = i - col;
    out.at<unsigned short>(base + marlin::scale(col, single)) = scales.at<unsigned short>(i);
    if (zeros.ptr && col % 8 == 0) {
      unsigned word = 0;
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned source = marlin::scale(col + (j % 4) * 2 + j / 4, false);
        word |= nibble(zeros, base + marlin::awq(source)) << (j * 4);
      }
      packed.at<unsigned>(i / 8) = word;
    }
  }
}
struct Native final : Marlin<contracts::W4MarlinParameters> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    rearrange<<<blocks(a.scales.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.scales), View(a.scales_out), View(a.qzeros), View(a.zeros_out),
        v.group_size == -1 || v.group_size >= v.size_k);
    check_launch();
  }
};
} // namespace
