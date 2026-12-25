#pragma once
#include "routed_kernel.h"
#include <infini/ops/contracts/masked_fill_rows.h>

namespace {
__global__ void fill_rows(IndexView ids, View live, IndexView out, int64_t fill) {
  for (Size i = worker(); i < ids.count; i += workers())
    out.write(i, live.at<int8_t>(i / ids.sizes[1]) ? ids.read(i) : fill);
}
struct Native final : RoutedKernel<contracts::MaskedFillRows> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.ids.numel()) return;
    fill_rows<<<blocks(a.ids.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        IndexView(a.ids), View(a.mask), IndexView(a.out), v.fill_value);
    check_launch();
  }
};
} // namespace
