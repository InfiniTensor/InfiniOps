#pragma once
#include "device.h"
#include <infini/ops/contracts/clover_live_mask.h>

namespace {
__global__ void snapshot(IndexView ids, IndexView previous, View live, int64_t mask, bool refresh) {
  for (Size i = worker(); i < ids.count; i += workers()) {
    const int64_t cur = ids.read(i);
    live.at<int8_t>(i) = refresh || cur == mask || previous.read(i) == mask;
    previous.write(i, cur);
  }
}
struct Native final : RoutedKernel<contracts::CloverLiveMask> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.ids.numel()) return;
    snapshot<<<blocks(a.ids.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        IndexView(a.ids), IndexView(a.previous), View(a.live), v.mask_id, v.refresh);
    check_launch();
  }
};
} // namespace
