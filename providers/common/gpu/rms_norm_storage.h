#pragma once
#include "storage_map.h"
#include <infini/ops/contracts/rms_norm.h>

namespace {
// The v1 contract requires FP32 reduction and scaling even for FP64 storage.
struct Normalize {
  View x, w, out;
  Size width;
  float eps;
  __device__ void operator()(Size row) const {
    const Size start = row * width;
    float sum = 0;
    for (Size i = 0; i < width; ++i) {
      const float v = float(x.at<double>(start + i));
      sum += v * v;
    }
    const float divisor = sqrtf(sum / float(width) + eps);
    for (Size i = 0; i < width; ++i)
      out.at<double>(start + i) = float(x.at<double>(start + i)) * float(w.at<double>(i)) / divisor;
  }
};
struct Native final : Logical<contracts::RmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!(a.input.dtype() == DataType::kFloat64 && a.weight.dtype() == DataType::kFloat64))
      return Support::No("outside RmsNorm storage kernel domain");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size width = a.input.size(-1);
    submit_map(ctx, a.input.numel() / width,
               Normalize{View(a.input), View(a.weight), View(a.out), width, v.eps});
  }
};
} // namespace
