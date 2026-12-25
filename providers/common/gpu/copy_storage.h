#pragma once
#include "storage_map.h"
#include <infini/ops/contracts/copy.h>

namespace {
struct CopyBytes {
  View x, y;
  Size bytes;
  __device__ void operator()(Size i) const {
    const auto *src = static_cast<const char *>(x.ptr) + x.offset(i) * bytes;
    auto *dst = static_cast<char *>(y.ptr) + y.offset(i) * bytes;
    for (Size j = 0; j < bytes; ++j) dst[j] = src[j];
  }
};
struct Native final : Logical<contracts::Copy> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!(integral_or_double(a.out.dtype())))
      return Support::No("outside Copy storage kernel domain");
    return Logical::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.input.data() == a.out.data()) return;
    submit_map(ctx, a.out.numel(), CopyBytes{expanded(a.input, a.out), View(a.out), a.out.element_size()});
  }
};
} // namespace
