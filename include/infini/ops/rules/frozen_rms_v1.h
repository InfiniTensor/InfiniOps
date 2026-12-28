#pragma once
#include <infini/ops/rules/norm_gate_v1.h>

namespace infini::ops::rules {
template<unsigned Version, class Args, class Attrs>
Support frozen_rms_norm(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!positive(v.eps) || !rows(a.x, a.w, a.r) || !same(a.y, a.x))
    return Support::No("invalid frozen RMSNorm operands");
  return tensor_layout({&a.x, &a.w}, {&a.y, &a.r}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support frozen_rms_norm_backward(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!rows(a.x, a.w, a.r) || !same(a.dy, a.x) || !same(a.dx, a.x))
    return Support::No("invalid frozen RMSNorm gradients");
  return tensor_layout({&a.dy, &a.x, &a.w, &a.r}, {&a.dx}, storage);
}
} // namespace infini::ops::rules
