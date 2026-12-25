#pragma once
#include "routed_kernel.h"
#include <infini/ops/contracts/grouped_dot_rms_gate.h>

namespace {
__global__ void grouped_dot_gating(Floating key, Floating value, Floating query, Floating key_w,
                           Floating query_w, Floating conv_w, Floating gated, Floating normed,
                           float eps) {
  const Size width = value.sizes[1], hidden = query.sizes[1];
  for (Size group = worker(); group < query.count / width; group += workers()) {
    const Size start = group * width, offset = start % hidden;
    float ks = 0, qs = 0;
    for (Size i = 0; i < width; ++i) {
      const float k = key.read(start + i), q = query.read(start + i);
      ks += k * k;
      qs += q * q;
    }
    const float inv = 1.f / float(width);
    const float kn = 1.f / sqrtf(ks * inv + eps), qn = 1.f / sqrtf(qs * inv + eps);
    float dot = 0;
    for (Size i = 0; i < width; ++i) {
      const float k = key.rounded(key.read(start + i) * kn * (1.f + key_w.read(offset + i)));
      const float q = query.rounded(query.read(start + i) * qn * (1.f + query_w.read(offset + i)));
      dot += key.rounded(k * q);
    }
    const float d = key.rounded(key.rounded(dot) / sqrtf(float(width)));
    const float mag = key.rounded(sqrtf(fmaxf(fabsf(d), 1.e-6f)));
    const float gate = key.rounded(logistic(d == 0 ? 0 : (d < 0 ? -mag : mag)));
    float ss = 0;
    for (Size i = 0; i < width; ++i) {
      const float x = gated.rounded(gate * value.read((start / hidden) * width + i));
      gated.write(start + i, x);
      ss += x * x;
    }
    const float rms = 1.f / sqrtf(ss * inv + eps);
    for (Size i = 0; i < width; ++i)
      normed.write(start + i, gated.read(start + i) * rms * (1.f + conv_w.read(offset + i)));
  }
}
struct Native final : RoutedKernel<contracts::GroupedDotRmsGate> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.hidden.numel()) return;
    grouped_dot_gating<<<blocks(a.hidden.numel() / a.value.size(1)), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.key), Floating(a.value), Floating(a.hidden), Floating(a.norm_key_w),
        Floating(a.norm_query_w), Floating(a.norm_conv_w), Floating(a.gated), Floating(a.normed), v.eps);
    check_launch();
  }
};
} // namespace
