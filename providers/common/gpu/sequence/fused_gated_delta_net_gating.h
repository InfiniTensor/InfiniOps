#pragma once
#include "../routed_kernel.h"
#include <infini/ops/contracts/fused_gated_delta_net_gating.h>

namespace {
__global__ void gates(Floating logs, Floating a, Floating b, Floating bias,
                      Floating g, Floating beta_out, float beta, float threshold) {
  for (Size i = worker(); i < a.count; i += workers()) {
    const Size c = i % a.sizes[2];
    const float z = a.read(i) + bias.read(c);
    const float u = z * beta;
    const float softplus = u > threshold ? z : log1pf(expf(u)) / beta;
    g.write(i, -expf(logs.read(c)) * softplus);
    beta_out.write(i, logistic(b.read(i)));
  }
}
struct Native final : RoutedKernel<contracts::FusedGatedDeltaNetGating> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.a.numel()) return;
    gates<<<blocks(a.a.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.a_log), Floating(a.a), Floating(a.b), Floating(a.dt_bias),
        Floating(a.g), Floating(a.beta_output), v.beta, v.threshold);
    check_launch();
  }
};
} // namespace
