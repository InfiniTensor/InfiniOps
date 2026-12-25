#pragma once
#include "device.h"
#include <infini/ops/contracts/mamba_selective_scan.h>

namespace {
__global__ void scan_sequence(Floating out, Floating x, Floating dt, Floating b, Floating c,
                              Floating logs, Floating d, Floating gate, Floating bias, Floating state) {
  const Size length = x.sizes[1], channels = x.sizes[2], width = state.sizes[2];
  for (Size lane = worker(); lane < x.sizes[0] * channels; lane += workers()) {
    const Size ch = lane % channels;
    for (Size t = 0; t < length; ++t) {
      const Size row = (lane / channels) * length + t, pos = row * channels + ch;
      const float input = x.read(pos), z = dt.read(pos) + bias.read(ch);
      const float step = z > 20.f ? z : log1pf(expf(z));
      float result = 0;
      for (Size j = 0; j < width; ++j) {
        const Size s = lane * width + j, k = row * width + j;
        const float decayed = expf(-expf(logs.read(ch * width + j)) * step) * state.read(s);
        const float next = decayed + step * b.read(k) * input;
        state.write(s, next);
        result += next * c.read(k);
      }
      const float g = gate.read(pos);
      out.write(pos, (result + d.read(ch) * input) * (g / (1.f + expf(-g))));
    }
  }
}
struct Native final : RoutedKernel<contracts::MambaSelectiveScan> {
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.x.numel()) return;
    scan_sequence<<<blocks(a.x.size(0) * a.x.size(2)), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.output), Floating(a.x), Floating(a.dt), Floating(a.b), Floating(a.c), Floating(a.a_log),
        Floating(a.d), Floating(a.gate), Floating(a.dt_bias), Floating(a.state));
    check_launch();
  }
};
} // namespace
