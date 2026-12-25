#pragma once
#include "../routed_kernel.h"
#include <infini/ops/contracts/block_history_attention.h>

#include "block_history_attention_kernel.cuh"

namespace {
using namespace infini::ops::block_history_attention_gpu;
struct Native final : RoutedKernel<contracts::BlockHistoryAttention> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.block_size > 128 || a.q.size(3) > 256)
      return Support::No("block attention supports blocks <= 128 and key width <= 256");
    return RoutedKernel::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size count = a.v.size(1) * a.v.size(2);
    if (!count) return;
    memory_attention<<<unsigned(std::min<Size>(count, 65535)), 128, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.q), Floating(a.k), Floating(a.v), Floating(a.state), IndexView(a.indices), static_cast<const int8_t *>(a.valid.data()),
        Floating(a.logit_scale), Floating(a.history_bias), Floating(a.history_scale), Floating(a.out), v.block_size,
        float(v.reference_count));
    check_launch();
  }
};
} // namespace
