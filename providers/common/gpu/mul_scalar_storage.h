#pragma once
#include "storage_map.h"
#include <infini/ops/contracts/mul_scalar.h>

namespace {
struct Scale {
  View x, y;
  double alpha;
  __device__ void operator()(Size i) const { y.at<double>(i) = x.at<double>(i) * alpha; }
};
struct Native final : Logical<contracts::MulScalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!(a.out.dtype() == DataType::kFloat64))
      return Support::No("outside MulScalar storage kernel domain");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    submit_map(ctx, a.out.numel(), Scale{View(a.input), View(a.out), v.alpha});
  }
};
} // namespace
