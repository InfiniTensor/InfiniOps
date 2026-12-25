#pragma once
#include "storage_map.h"
#include <infini/ops/contracts/masked_fill_scalar.h>

namespace {
struct Masked {
  View x, mask, y;
  double value;
  __device__ void operator()(Size i) const {
    y.at<double>(i) = mask.at<bool>(i) ? value : x.at<double>(i);
  }
};
struct Native final : Logical<contracts::MaskedFillScalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!(a.input.dtype() == DataType::kFloat64))
      return Support::No("outside MaskedFillScalar storage kernel domain");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    submit_map(ctx, a.out.numel(), Masked{expanded(a.input, a.out), expanded(a.mask, a.out),
                                         View(a.out), v.value});
  }
};
} // namespace
