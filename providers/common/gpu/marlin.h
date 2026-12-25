#pragma once
#include "floating.h"
#define INFINIOPS_MARLIN_FN __host__ __device__ inline
#include "../marlin/layout.h"

namespace {
template<class C> struct Marlin : sdk::Implementation<C> {
  static Support supports(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) {
    bool ok = current(ctx.device.index());
    // Layout helpers use unsigned column and nibble offsets. The packed
    // weights have eight nibbles per storage element.
    C::visit_tensors(a, [&](const char *name, const Tensor &t, std::string_view) {
      for (std::size_t dim : t.shape()) ok = ok && dim <= UINT32_MAX;
      if (std::string_view(name) == "packed_weight")
        ok = ok && t.numel() <= (UINT32_MAX / 8u + 1u);
      ok = ok && t.device() == ctx.device && t.ndim() <= 2 &&
           std::all_of(t.strides().begin(), t.strides().end(), [](auto s) { return s >= 0; });
    });
    return ok ? Support::Yes() : Support::No("Marlin needs active device, nonnegative strides and 32-bit layout offsets");
  }
};
__device__ unsigned nibble(const View &v, Size i) {
  return (v.at<unsigned>(i / 8) >> (4 * (i % 8))) & 15;
}
} // namespace
