#pragma once
#include "logical.h"
#include <infini/ops/contracts/write_paged_kv.h>
namespace {
__global__ void scatter_cache(View x, View slots, View y, Size row, Size bytes) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < slots.count * row; i += gridDim.x * blockDim.x) {
    const auto slot = slots.at<long long>(i / row);
    if (slot < 0 || Size(slot) >= y.sizes[0] * y.sizes[1]) continue;
    const Size dst = y.offset(Size(slot) * row + i % row), src = x.offset(i);
    for (Size b = 0; b < bytes; ++b)
      static_cast<char *>(y.ptr)[dst * bytes + b] = static_cast<const char *>(x.ptr)[src * bytes + b];
  }
}
struct Native final : Logical<contracts::WritePagedKv> {
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.slot_mapping.numel()) return;
    auto run = [&](const Tensor &x, const Tensor &y) {
      const auto row = x.size(1) * x.size(2);
      scatter_cache<<<blocks(row * a.slot_mapping.numel()),256,0,static_cast<Stream>(ctx.stream)>>>(
          View(x), View(a.slot_mapping), View(y), row, x.element_size());
      check_launch();
    };
    run(a.key, a.key_cache);
    run(a.value, a.value_cache);
  }
};
} // namespace
