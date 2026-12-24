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
  return unary_detail::validate_inputs({&a.input, &a.other, &a.mask}, a.out, storage);
}
} // namespace infini::ops::rules
