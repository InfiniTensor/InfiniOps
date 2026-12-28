#pragma once
#include "kernel.h"

namespace infini::ops::aten_ops {
// Reduce to |z| <= 1/2 before evaluating the arcsine series. This avoids
// cancellation in acos near +1. The first omitted term is below 9e-10,
// and the remaining terms shrink by at least a factor of four.
inline at::Tensor principal_asin(const at::Tensor &z) {
  constexpr int degree = 10;
  constexpr auto coefficient = [](int n) {
    double a = 1.;
    for (int i = 1; i <= n; ++i) a *= (2. * i - 1.) / (2. * i);
    return a / (2. * n + 1.);
  };
  auto square = z * z;
  auto p = at::full_like(z, coefficient(degree));
  for (int i = degree - 1; i >= 0; --i) p.mul_(square).add_(coefficient(i));
  return p.mul_(z);
}

// Keep the generated device out overload for its qualified dtypes. Use
// ATen primitives on the same stream for the excluded FP32 domain.
template<class Native, bool Cosine>
struct AccurateArc : Native {
  using Args = typename Native::Args;
  using Attrs = typename Native::Attrs;
  static Support accepts(const Args &a, const Attrs &v) {
    return a.input.dtype() == DataType::kFloat32 ? Support::Yes() : Native::accepts(a, v);
  }
  static void run(const Args &a, const Attrs &v) {
    if (a.input.dtype() != DataType::kFloat32) return Native::run(a, v);
    if (!a.out.numel()) return;
    constexpr double pi = 3.14159265358979323846;
    auto x = view(a.input);
    auto ax = x.abs();
    auto center = ax <= 0.5;
    // Outside [-1, 1], sqrt of the negative half-angle argument yields NaN.
    auto z = at::where(center, x, ((1. - ax) * 0.5).sqrt());
    auto y = principal_asin(z);
    auto edge = y * 2.;
    auto result = Cosine
        ? at::where(center, pi / 2. - y, at::where(x < 0., pi - edge, edge))
        : at::where(center, y, at::where(x < 0., edge - pi / 2., pi / 2. - edge));
    view(a.out).copy_(result);
  }
};
} // namespace infini::ops::aten_ops
