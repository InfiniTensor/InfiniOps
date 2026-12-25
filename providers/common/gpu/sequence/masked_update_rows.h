#pragma once
#include "../routed_kernel.h"
#include <infini/ops/contracts/masked_update_rows.h>

namespace {
template<class T>
__global__ void merge_cache(View fresh, View live, View cache, View out) {
  for (Size i = worker(); i < fresh.count; i += workers()) {
    if (live.at<int8_t>(i / fresh.sizes[1])) cache.at<T>(i) = fresh.at<T>(i);
    out.at<T>(i) = cache.at<T>(i);
  }
}
struct Native final : RoutedKernel<contracts::MaskedUpdateRows> {
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    const auto stream = static_cast<Stream>(ctx.stream);
    const auto grid = blocks(a.out.numel());
    if (a.out.element_size() == 4)
      merge_cache<uint32_t><<<grid, 256, 0, stream>>>(View(a.fresh), View(a.mask), View(a.cache), View(a.out));
    else
      merge_cache<uint16_t><<<grid, 256, 0, stream>>>(View(a.fresh), View(a.mask), View(a.cache), View(a.out));
    check_launch();
  }
};
} // namespace
