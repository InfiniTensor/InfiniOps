#pragma once
#include "../routed_kernel.h"
#include <infini/ops/contracts/update_id_mask.h>

namespace {
__global__ void snapshot(IndexView ids, IndexView previous, View live, int64_t mask, bool refresh) {
  for (Size i = worker(); i < ids.count; i += workers()) {
    const int64_t cur = ids.read(i);
    live.at<int8_t>(i) = refresh || cur == mask || previous.read(i) == mask;
    previous.write(i, cur);
  }
}
struct Native final : RoutedKernel<contracts::UpdateIdMask> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.ids.numel()) return;
    snapshot<<<blocks(a.ids.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        IndexView(a.ids), IndexView(a.previous), View(a.mask), v.mask_id, v.refresh);
    check_launch();
  }
};
} // namespace
