#pragma once
#include "dense.h"
#include <infini/ops/contracts/moe_decode_dense.h>

namespace {
struct Native final : RoutedKernel<contracts::MoeDecodeDense> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!fits(a.topk_ids.numel(), a.w2.size(2)))
      return Support::No("routed activation workspace exceeds address range");
    return RoutedKernel::supports(ctx, a, v);
  }
  Native(const Context &, const Args &a, const Attrs &)
      : bytes(sizeof(float) * a.topk_ids.numel() * a.w2.size(2)) {}
  Size workspace_size_in_bytes() const override { return bytes; }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    check_projection_workspace<Contract>(ctx, a, bytes, alignof(float));
    project(static_cast<Stream>(ctx.stream),
            {Floating(a.hidden), Floating(a.w13), Floating(a.w2), {}, {},
             Floating(a.topk_weights), Floating(a.out), View(a.topk_ids), a.w2.size(0), a.w2.size(2), nullptr},
            static_cast<float *>(ctx.workspace));
  }
  Size bytes;
};
} // namespace
