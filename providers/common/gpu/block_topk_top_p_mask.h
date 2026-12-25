#pragma once
#include "routed_kernel.h"
#include <infini/ops/contracts/block_topk_top_p_mask.h>

#include "block_topk_top_p_mask_kernel.cuh"

namespace {
using namespace infini::ops::block_topk_top_p_mask_gpu;
struct Native final : RoutedKernel<contracts::BlockTopkTopPMask> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.logits.size(1) > capacity) return Support::No("block mask supports at most 256 columns");
    return RoutedKernel::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size count = a.logits.size(0) / v.block_size;
    if (!count) return;
    block_mask<<<unsigned(std::min<Size>(count, 65535)), capacity, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.logits), Floating(a.out), v.block_size, v.top_k, float(v.top_p));
    check_launch();
  }
};
} // namespace
