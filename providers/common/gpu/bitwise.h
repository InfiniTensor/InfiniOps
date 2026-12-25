#pragma once
#include "view.h"

namespace {
template<class C> struct BitwiseKernel : sdk::Implementation<C> {
  using Args = typename C::Args;
  static Support domain(const Context &ctx, const Args &a) {
    bool valid = current(ctx.device.index());
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      valid = valid && t.device() == ctx.device && t.ndim() <= 5 &&
              std::all_of(t.strides().begin(), t.strides().end(), [](auto s) { return s >= 0; });
    });
    return valid ? Support::Yes() : Support::No("requires active device and nonnegative views of rank <=5");
  }
};
__device__ inline void copy_bits(const View &x, Size src, const View &out, Size dst, Size bytes) {
  const auto *from = static_cast<const unsigned char *>(x.ptr) + x.offset(src) * bytes;
  auto *to = static_cast<unsigned char *>(out.ptr) + out.offset(dst) * bytes;
  for (Size j = 0; j < bytes; ++j) to[j] = from[j];
}
} // namespace
