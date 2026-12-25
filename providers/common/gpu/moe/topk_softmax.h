#pragma once
#include "selection.h"
#include <infini/ops/contracts/topk_softmax.h>

namespace {
struct Native final : RoutedKernel<contracts::TopkSoftmax> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size rows = a.input.size(0);
    if (!rows) return;
    select_routes<false, false><<<blocks(rows), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.bias), View(a.padding), Floating(a.weights),
        IndexView(a.indices), View(a.token_indices), v.renormalize,
        v.softcap, v.min_sum, 1.f, Floating(), 0);
    check_launch();
  }
};
} // namespace
