#pragma once
#include "typed_view.h"
#include <infini/ops/contracts/softmax.h>

namespace {
template<bool Wide, class In, class Out>
__global__ void compute(In x, Out y, Size width, Size step, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const Size base = (i / step) * step * width + i % step;
    // Widen operands before subtraction and preserve FP64 through the store.
    if constexpr (Wide) {
      double peak = -INFINITY;
      for (Size j = 0; j < width; ++j)
        peak = fmax(peak, double(x.read(base + j * step)));
      double sum = 0;
      for (Size j = 0; j < width; ++j)
        sum += exp(double(x.read(base + j * step)) - peak);
      for (Size j = 0; j < width; ++j) {
        const Size p = base + j * step;
        y.template at<double>(p) = exp(double(x.read(p)) - peak) / sum;
      }
      continue;
    }
    float peak = -INFINITY;
    for (Size j = 0; j < width; ++j) {
      const float v = y.rounded(x.read(base + j * step));
      peak = fmaxf(peak, v);
    }
    float sum = 0;
    for (Size j = 0; j < width; ++j)
      sum += expf(y.rounded(x.read(base + j * step)) - peak);
    for (Size j = 0; j < width; ++j) {
      const Size p = base + j * step;
      y.write(p, expf(y.rounded(x.read(p)) - peak) / sum);
    }
  }
}

struct Native final : FloatingKernel<contracts::Softmax> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!a.input.ndim() || a.input.size(v.dim) > 16384)
      return Support::No("mixed softmax requires an explicit bounded axis");
    return domain(ctx, a, nullptr, DataType::kInt64, &a.out);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.input.numel();
    if (!n) return;
    const Size width = a.input.size(v.dim);
    const Size axis = v.dim < 0 ? v.dim + a.input.ndim() : v.dim;
    Size step = 1;
    for (Size d = axis + 1; d < a.input.ndim(); ++d) step *= a.input.size(d);
    const Size rows = n / width;
    const auto stream = static_cast<Stream>(ctx.stream);
    Floating input(a.input), output(a.out);
    if (input.storage == Floating::F32 && output.storage == Floating::F16)
      compute<false><<<blocks(rows), 256, 0, stream>>>(
          TypedView<float>(a.input), TypedView<__half>(a.out), width, step, rows);
    else if (output.storage == Floating::F64)
      compute<true><<<blocks(rows), 256, 0, stream>>>(input, output, width, step, rows);
    else
      compute<false><<<blocks(rows), 256, 0, stream>>>(input, output, width, step, rows);
    check_launch();
  }
};
} // namespace
