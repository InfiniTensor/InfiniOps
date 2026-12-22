#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support where_tensor(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  if (a.input.dtype() != a.out.dtype() || a.other.dtype() != a.out.dtype() ||
      a.mask.dtype() != DataType::kBool || a.mask.shape() != a.out.shape() ||
      a.input.shape() != a.out.shape() || a.other.shape() != a.out.shape())
    return Support::No("WhereTensor requires compatible dtypes and matching shapes");
  for (const auto *x : {&a.input, &a.other, &a.mask}) {
    auto valid = unary_detail::validate_storage(*x, a.out, storage, unary_detail::Aliasing::Disjoint);
    if (!valid) return valid;
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
