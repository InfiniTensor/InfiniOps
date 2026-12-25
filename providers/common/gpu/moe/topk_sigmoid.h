#pragma once
#include "selection.h"
#include <infini/ops/contracts/topk_sigmoid.h>

namespace {
struct Native final : RoutedKernel<contracts::TopkSigmoid> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size rows = a.input.size(0);
    if (!rows) return;
    select_routes<true, false><<<blocks(rows), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.bias), View(a.padding), Floating(a.weights),
        IndexView(a.indices), View(a.token_indices), v.renormalize,
        0.f, 0.f, float(v.routed_scaling_factor), Floating(), 0);
    check_launch();
  }
};
} // namespace
