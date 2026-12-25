#pragma once
#include "storage_map.h"
#include <infini/ops/contracts/cast.h>

namespace {
template<class T> struct Convert {
  View x, y;
  __device__ void operator()(Size i) const { y.at<T>(i) = static_cast<T>(x.at(i)); }
};
struct Native final : Logical<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!(a.input.dtype() == DataType::kFloat32 &&
          (integral_or_double(a.out.dtype()) || a.out.dtype() == DataType::kBool)))
      return Support::No("outside Cast storage kernel domain");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    dispatch_storage(a.out.dtype(), [&](auto t) {
      submit_map(ctx, a.out.numel(), Convert<decltype(t)>{View(a.input), View(a.out)});
    });
  }
};
} // namespace
