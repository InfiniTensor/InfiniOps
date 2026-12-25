#pragma once
#include "conv.h"
#include <infini/ops/contracts/ple_paged_depthwise_conv1d.h>

namespace {
struct Native final : RoutedKernel<contracts::PlePagedDepthwiseConv1d> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto slots = pool(a.input, a.state, {}, {}, IndexView(a.init_indices), IndexView(a.final_indices));
    submit_conv(ctx, slots, a.input, a.weight, {}, a.out, v.dilation);
  }
};
} // namespace
