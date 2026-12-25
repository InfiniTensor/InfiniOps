#pragma once
#include "floating.h"
namespace {
// Per-contract validation supplies shapes, type relationships and alias rules.
// Reject any metadata that cannot be represented by our by-value kernel views.
template<class C> struct Logical : sdk::Implementation<C> {
  static Support supports(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) {
    bool ok = current(ctx.device.index());
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      ok = ok && t.ndim() <= 5 && t.device() == ctx.device &&
           std::all_of(t.strides().begin(), t.strides().end(), [](auto s) { return s >= 0; });
    });
    return ok ? Support::Yes() : Support::No("requires nonnegative strides, rank <=5 and active device");
  }
};
struct Index : View {
  bool wide;
  explicit Index(const Tensor &t) : View(t), wide(t.dtype() == DataType::kInt64) {}
  __device__ long long read(Size i) const { return wide ? at<long long>(i) : at<int>(i); }
};
} // namespace
