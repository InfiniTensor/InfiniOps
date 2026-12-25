#pragma once
#include "dense.h"
#include <infini/ops/contracts/moe_fused_dense.h>

namespace {
struct Native final : RoutedKernel<contracts::MoeFusedDense> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!fits(a.ids.numel(), a.w2.size(2)))
      return Support::No("routed activation workspace exceeds address range");
    return RoutedKernel::supports(ctx, a, v);
  }
  Native(const Context &, const Args &a, const Attrs &)
      : bytes(sizeof(float) * a.ids.numel() * a.w2.size(2)) {}
  Size workspace_size_in_bytes() const override { return bytes; }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    check_projection_workspace<Contract>(ctx, a, bytes, alignof(float));
    project(static_cast<Stream>(ctx.stream),
            {Floating(a.hidden), Floating(a.w13), Floating(a.w2), Floating(a.bias1), Floating(a.bias2),
             Floating(a.weights), Floating(a.output), View(a.ids), a.w2.size(0), a.w2.size(2), nullptr},
            static_cast<float *>(ctx.workspace));
  }
  Size bytes;
};
} // namespace
