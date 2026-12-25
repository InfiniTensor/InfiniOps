#pragma once
#include "floating.h"

namespace {
// Mixed-precision and reduced storage use Floating. A homogeneous FP64
// invocation must never take its FP32 conversion path.
struct FP64View : View {
  using View::View;
  __device__ double read(Size i, double missing = 0) const { return ptr ? at<double>(i) : missing; }
  __device__ void write(Size i, double x) const { at<double>(i) = x; }
};
template<class C> struct PrecisionKernel : FloatingKernel<C> {
  using Args = typename C::Args;
  static Support domain(const Context &ctx, const Args &a, const Tensor *indices = nullptr) {
    bool wide = current(ctx.device.index());
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      wide = wide && t.device() == ctx.device && t.ndim() <= 5 &&
             t.dtype() == (&t == indices ? DataType::kInt64 : DataType::kFloat64) &&
             std::all_of(t.strides().begin(), t.strides().end(), [](auto s) { return s >= 0; });
    });
    if (wide) return Support::Yes();
    return FloatingKernel<C>::domain(ctx, a, indices);
  }
};
} // namespace
