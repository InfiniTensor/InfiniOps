#pragma once
#include "conv.h"
#include <infini/ops/contracts/causal_conv1d.h>

namespace {
struct Native final : RoutedKernel<contracts::CausalConv1d> {
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto slots = pool(a.input, a.conv_state, a.final_conv_state, IndexView(a.cu_seqlens),
                            IndexView(a.initial_state_indices), IndexView(a.final_state_indices));
    submit_conv(ctx, slots, a.input, a.weight, Floating(a.bias), a.out, 1);
  }
};
} // namespace
