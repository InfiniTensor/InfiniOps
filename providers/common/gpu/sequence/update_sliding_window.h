#pragma once
#include "../routed_kernel.h"
#include <infini/ops/contracts/update_sliding_window.h>

namespace {
__global__ void roll_history(View history, View ids, IndexView initial, IndexView final, Size length) {
  const Size width = history.sizes[1];
  for (Size r = worker(); r < initial.count; r += workers()) {
    const Size src = Size(initial.read(r)), dst = Size(final.read(r));
    if (src >= history.sizes[0] || dst >= history.sizes[0]) continue;
    for (Size j = 0; j < width; ++j) {
      const Size pos = length + j;
      history.at<int64_t>(dst * width + j) = pos < width
          ? history.at<int64_t>(src * width + pos)
          : ids.at<int64_t>(r * length + (pos - width));
    }
  }
}
struct Native final : RoutedKernel<contracts::UpdateSlidingWindow> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.init_indices.numel()) return;
    roll_history<<<blocks(a.init_indices.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.history), View(a.ids), IndexView(a.init_indices), IndexView(a.final_indices), v.sequence);
    check_launch();
  }
};
} // namespace
