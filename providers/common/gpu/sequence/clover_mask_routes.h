#pragma once
#include "device.h"
#include <infini/ops/contracts/clover_mask_routes.h>

namespace {
__global__ void mask_routes(IndexView ids, View live, IndexView out, int64_t experts) {
  for (Size i = worker(); i < ids.count; i += workers())
    out.write(i, live.at<int8_t>(i / ids.sizes[1]) ? ids.read(i) : experts);
}
struct Native final : RoutedKernel<contracts::CloverMaskRoutes> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.ids.numel()) return;
    mask_routes<<<blocks(a.ids.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        IndexView(a.ids), View(a.live), IndexView(a.out), v.num_experts);
    check_launch();
  }
};
} // namespace
