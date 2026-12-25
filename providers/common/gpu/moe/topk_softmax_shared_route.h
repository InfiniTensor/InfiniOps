#pragma once
#include "selection.h"
#include <infini/ops/contracts/topk_softmax_shared_route.h>

namespace {
struct Native final : RoutedKernel<contracts::TopkSoftmaxSharedRoute> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size rows = a.gating_output.size(0);
    if (!rows) return;
    select_routes<false, true><<<blocks(rows), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.gating_output), Floating(a.bias), View(a.is_padding),
        Floating(a.topk_weights), IndexView(a.topk_indices), View(a.token_expert_indices),
        v.renormalize, v.softcap, v.min_sum, 1.f, Floating(a.shared_logits), v.shared_expert);
    check_launch();
  }
};
} // namespace
