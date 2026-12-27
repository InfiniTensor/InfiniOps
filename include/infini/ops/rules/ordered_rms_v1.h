#pragma once
#include <infini/ops/rules/norm_gate_v1.h>

namespace infini::ops::rules {
namespace ordered_rms {
inline bool dense(std::initializer_list<const Tensor *> tensors, bool storage) {
  for (auto *t : tensors) {
    if (!t) continue;
    if (!t->IsContiguous() ||
        (storage && reinterpret_cast<std::uintptr_t>(t->data()) % t->element_size()))
      return false;
  }
  return true;
}
inline bool domain(const Tensor &x, const Tensor &w, const Tensor &r) {
  return norm_gate::rows(x, w, r) && x.size(1) == 2560 && x.size(0) <= 1024;
}
} // namespace ordered_rms

template<unsigned Version, class Args, class Attrs>
Support ordered_rms_norm(const Context &, const Args &a, const Attrs &v, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!positive(v.eps) || !ordered_rms::domain(a.x, a.w, a.r) || !same(a.y, a.x) ||
      a.skip.has_value() != a.sum.has_value() || !optional_match(a.skip, a.x) ||
      !optional_match(a.sum, a.x) ||
      !ordered_rms::dense({&a.x, ptr(a.skip), &a.w, ptr(a.sum), &a.y, &a.r}, storage))
    return Support::No("invalid dense ordered OFFSET RMSNorm operands");
  return tensor_layout({&a.x, ptr(a.skip), &a.w}, {ptr(a.sum), &a.y, &a.r}, storage);
}

template<unsigned Version, class Args, class Attrs>
Support ordered_rms_norm_backward(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  using namespace norm_gate;
  if (!ordered_rms::domain(a.x, a.w, a.r) || !same(a.dy, a.x) || !same(a.dx, a.x) ||
      (a.dsum && !a.dskip) || !optional_match(a.dsum, a.x) || !optional_match(a.dskip, a.x) ||
      !optional_match(a.dw, a.w) ||
      !ordered_rms::dense({&a.dy, ptr(a.dsum), &a.x, &a.w, &a.r, &a.dx,
                          ptr(a.dskip), ptr(a.dw)}, storage))
    return Support::No("invalid dense ordered OFFSET RMSNorm gradients");
  return tensor_layout({&a.dy, ptr(a.dsum), &a.x, &a.w, &a.r},
                       {&a.dx, ptr(a.dskip), ptr(a.dw)}, storage);
}
} // namespace infini::ops::rules
