#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support less_equal_int64(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  if (a.input.dtype() != DataType::kInt64 || a.other.dtype() != DataType::kInt64 ||
      a.out.dtype() != DataType::kBool ||
      a.input.shape() != a.out.shape() || a.other.shape() != a.out.shape())
    return Support::No("LessEqualInt64 requires compatible dtypes and matching shapes");
  return unary_detail::validate_inputs({&a.input, &a.other}, a.out, storage);
}
} // namespace infini::ops::rules
