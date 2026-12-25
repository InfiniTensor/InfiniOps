#pragma once
#include "storage_map.h"
#include <infini/ops/contracts/add.h>

namespace {
template<class T> struct Binary {
  View x, y, z;
  __device__ void operator()(Size i) const {
    const auto a = x.at<T>(i), b = y.at<T>(i);
    if constexpr (std::is_integral_v<T>)
      z.at<T>(i) = static_cast<T>(std::uint64_t(a) + std::uint64_t(b));
    else
      z.at<T>(i) = a + b;
  }
};
struct Native final : Logical<contracts::Add> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!(integral_or_double(a.out.dtype()) && v.alpha == 1.0))
      return Support::No("outside Add storage kernel domain");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    dispatch_storage(a.out.dtype(), [&](auto t) {
      submit_map(ctx, a.out.numel(), Binary<decltype(t)>{expanded(a.input, a.out),
                                                         expanded(a.other, a.out), View(a.out)});
    });
  }
};
} // namespace
