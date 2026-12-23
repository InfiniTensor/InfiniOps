#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support bool_row_indices(const Context &, const Args &a, const Attrs &,
                         bool require_storage, bool) {
  static_assert(Version == 1);
  if (a.input.dtype() != DataType::kBool || a.out.dtype() != DataType::kInt64 ||
      a.input.ndim() != 1 || a.out.ndim() != 1 || !a.input.size(0) ||
      a.input.size(0) > std::numeric_limits<std::int64_t>::max() / 2 ||
      a.out.size(0) != a.input.size(0) + 1)
    return Support::No("BoolRowIndices requires Bool[n] and INT64[n+1], n > 0");
  return unary_detail::validate_storage(a.input, a.out, require_storage,
                                         unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
