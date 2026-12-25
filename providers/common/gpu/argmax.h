#pragma once
#include "logical.h"
#include <infini/ops/contracts/argmax.h>
namespace {
template<class T> __global__ void exact_argmax(View input, View out, Size count, Size inner) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < out.count; i += gridDim.x * blockDim.x) {
    const Size base = i / inner * count * inner + i % inner;
    Size best = 0;
    T peak = input.at<T>(base);
    for (Size j = 1; j < count; ++j) {
      const T x = input.at<T>(base + j * inner);
      if (x > peak || (peak == peak && x != x)) {
        peak = x;
        best = j;
      }
    }
    out.at<int64_t>(i) = best;
  }
}
struct Native final : Logical<contracts::Argmax> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (a.input.dtype() != DataType::kInt32 && a.input.dtype() != DataType::kFloat64)
      return Support::No("wide argmax compares int32 or float64 in storage precision");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    Size count = a.input.numel(), inner = 1;
    if (v.dim && a.input.ndim()) {
      const Size dim = *v.dim < 0 ? *v.dim + a.input.ndim() : *v.dim;
      count = a.input.size(dim);
      for (Size i = dim + 1; i < a.input.ndim(); ++i) inner *= a.input.size(i);
    }
    const auto grid = blocks(a.out.numel());
    const auto stream = static_cast<Stream>(ctx.stream);
    if (a.input.dtype() == DataType::kInt32)
      exact_argmax<int><<<grid,256,0,stream>>>(View(a.input), View(a.out), count, inner);
    else exact_argmax<double><<<grid,256,0,stream>>>(View(a.input), View(a.out), count, inner);
    check_launch();
  }
};
} // namespace
