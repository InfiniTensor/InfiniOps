#pragma once
#include <infini/ops/rules/norm_gate_v1.h>

namespace infini::ops::rules {
template<unsigned Version, class Args, class Attrs>
Support ordered_rms_norm(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!positive(v.eps) || !rows(a.x, a.w, a.r) || !same(a.y, a.x) ||
      a.skip.has_value() != a.sum.has_value() || !optional_match(a.skip, a.x) ||
      !optional_match(a.sum, a.x))
    return Support::No("invalid ordered OFFSET RMSNorm operands");
  return tensor_layout({&a.x, ptr(a.skip), &a.w}, {ptr(a.sum), &a.y, &a.r}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support ordered_rms_norm_backward(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!rows(a.x, a.w, a.r) || !same(a.dy, a.x) || !same(a.dx, a.x) ||
      (a.dsum && !a.dskip) || !optional_match(a.dsum, a.x) || !optional_match(a.dskip, a.x) ||
      !optional_match(a.dw, a.w))
    return Support::No("invalid ordered OFFSET RMSNorm gradients");
  return tensor_layout({&a.dy, ptr(a.dsum), &a.x, &a.w, &a.r},
                       {&a.dx, ptr(a.dskip), ptr(a.dw)}, storage);
}
} // namespace infini::ops::rules
