#pragma once
#include "marlin.h"
#include <infini/ops/contracts/w4_marlin_repack.h>

namespace {
// Each thread owns a word. The four K pairs in a word straddle both
// halves of a 16x16 tile and its two groups of eight columns.
__global__ void repack(View q, View out, View perm, bool awq) {
  const Size n = out.sizes[1] / 2;
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < out.count; i += gridDim.x * blockDim.x) {
    const Size tile = i / 128;
    const Size base_k = tile / (n / 64) * 16 + (i / 4 % 4) * 2;
    const Size base_n = tile % (n / 64) * 64 + i % 4 * 16 + i / 16 % 8;
    unsigned word = 0;
    for (unsigned lane = 0; lane < 8; ++lane) {
      Size k = base_k + lane / 4 + (lane % 2) * 8;
      if (perm.ptr) k = perm.at<int>(k);
      if (k >= out.sizes[0] * 16) continue;
      const Size col = base_n + lane / 2 % 2 * 8;
      const Size src = awq ? k * n + marlin::awq(col) : (k / 8 * n + col) * 8 + k % 8;
      word |= nibble(q, src) << (4 * lane);
    }
    out.at<unsigned>(i) = word;
  }
}
struct Native final : Marlin<contracts::W4MarlinRepack> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    repack<<<blocks(a.out.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.qweight), View(a.out), View(a.perm), v.scheme == 0);
    check_launch();
  }
};
} // namespace
