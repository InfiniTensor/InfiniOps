#pragma once
#include "dense.h"
#include <infini/ops/contracts/routed_swiglu_moe.h>

namespace {
struct Native final : RoutedKernel<contracts::RoutedSwigluMoe> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!fits(a.ids.numel(), a.gate.front().size(0), a.gate.size()))
      return Support::No("expert table or intermediate exceeds available address range");
    return RoutedKernel::supports(ctx, a, v);
  }
  Native(const Context &, const Args &a, const Attrs &)
      : bytes(a.hidden.numel() ? sizeof(Matrices) * a.gate.size() +
              sizeof(float) * a.ids.numel() * a.gate.front().size(0) : 0) {}
  Size workspace_size_in_bytes() const override { return bytes; }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    check_projection_workspace<Contract>(ctx, a, bytes, alignof(Matrices));
    if (!a.hidden.numel()) return;
    const auto stream = static_cast<Stream>(ctx.stream);
    auto *table = static_cast<Matrices *>(ctx.workspace);
    for (Size base = 0; base < a.gate.size(); base += 8) {
      MatrixBatch batch{};
      const Size count = std::min<Size>(8, a.gate.size() - base);
      for (Size i = 0; i < count; ++i)
        batch.entries[i] = {Floating(a.gate[base + i]), Floating(a.up[base + i]), Floating(a.down[base + i])};
      bind_experts<<<1, 32, 0, stream>>>(batch, table + base, count);
      check_launch();
    }
    project(stream, {Floating(a.hidden), {}, {}, {}, {}, Floating(a.weights),
            Floating(a.output), View(a.ids), a.gate.size(), a.gate.front().size(0), table},
            reinterpret_cast<float *>(table + a.gate.size()));
  }
  Size bytes;
};
} // namespace
