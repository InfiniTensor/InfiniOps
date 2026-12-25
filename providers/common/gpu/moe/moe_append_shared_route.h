#pragma once
#include "../sequence/device.h"
#include <infini/ops/contracts/moe_append_shared_route.h>

namespace {
__global__ void append(Floating weights, IndexView ids, Floating shared,
                       Floating out, IndexView routes, int64_t expert) {
  const Size k = weights.sizes[1];
  for (Size i = worker(); i < out.count; i += workers()) {
    const Size row = i / (k + 1), col = i % (k + 1);
    if (col == k) {
      float x = shared.read(row);
      out.write(i, expert < 0 ? logistic(x) : x);
      routes.write(i, expert < 0 ? -1 - expert : expert);
    } else {
      out.write(i, weights.read(row * k + col));
      routes.write(i, ids.read(row * k + col));
    }
  }
}
struct Native final : RoutedKernel<contracts::MoeAppendSharedRoute> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out_ids.numel()) return;
    append<<<blocks(a.out_ids.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.topk_weights), IndexView(a.topk_ids), Floating(a.shared_weight),
        Floating(a.out_weights), IndexView(a.out_ids), v.shared_expert);
    check_launch();
  }
};
} // namespace
