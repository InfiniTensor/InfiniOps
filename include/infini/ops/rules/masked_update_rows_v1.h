#pragma once
#include <infini/ops/rules/multi_view_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support masked_update_rows(const Context &, const Args &a, const Attrs &,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.fresh, &a.mask},
      {&a.cache, &a.out}, storage, {{&a.fresh, &a.out}, {&a.cache, &a.out}});
  if (!ok) return ok;
  if (a.fresh.ndim() != 2 || !a.fresh.IsContiguous() || !a.mask.IsContiguous() ||
      !a.out.IsContiguous() || !a.cache.IsContiguous() ||
      a.fresh.size(0) != a.mask.numel() || a.mask.dtype() != DataType::kInt8 ||
      a.cache.shape() != a.fresh.shape() || a.out.shape() != a.fresh.shape() ||
      a.fresh.dtype() != a.cache.dtype() || a.fresh.dtype() != a.out.dtype() ||
      a.fresh.dtype() == DataType::kInt8)
    return Support::No("invalid cached values or validity");
  return Support::Yes();
}
} // namespace infini::ops::rules
