#pragma once
#include "device.h"
#include <infini/ops/contracts/clover_block_conv1d.h>

namespace {
__global__ void block_conv(Floating x, Floating state, IndexView slots, Floating left, View valid,
                           Floating right, Floating out, Size length) {
  const Size channels = x.sizes[1];
  for (Size i = worker(); i < x.count; i += workers()) {
    const Size row = i / channels, c = i % channels, slot = Size(slots.read(row / length));
    if (slot >= state.sizes[0] || !valid.at<int8_t>(row)) {
      out.write(i, 0);
      continue;
    }
    const Size pos = row % length;
    float sum = 0;
    for (Size tap = 0; tap < 4; ++tap) {
      float value = 0;
      if (pos + tap < 3) value = state.read((slot * channels + c) * 3 + pos + tap);
      else if (valid.at<int8_t>(row + tap - 3)) value = x.read((row + tap - 3) * channels + c);
      sum += left.read(c * 4 + tap) * value;
    }
    for (Size d = 1; d <= 3 && d + pos < length; ++d)
      if (valid.at<int8_t>(row + d)) sum += x.read(i + d * channels) * right.read(c * 3 + d - 1);
    out.write(i, sum * logistic(sum));
  }
}
struct Native final : RoutedKernel<contracts::CloverBlockConv1d> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    block_conv<<<blocks(a.out.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.state), IndexView(a.indices), Floating(a.weight),
        View(a.valid), Floating(a.right_weight), Floating(a.out), v.block_size);
    check_launch();
  }
};
} // namespace
