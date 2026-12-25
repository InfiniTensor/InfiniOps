#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <infini/ops/rules/block_metadata_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support masked_fill_rows(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.ids, &a.mask},
      {&a.out}, storage, {{&a.ids, &a.out}});
  if (!ok) return ok;
  if (a.ids.ndim() != 2 || a.ids.shape() != a.out.shape() ||
      !a.ids.IsContiguous() || !a.out.IsContiguous() || !a.mask.IsContiguous() ||
      a.ids.size(0) != a.mask.numel() || a.mask.dtype() != DataType::kInt8 ||
      a.ids.dtype() != a.out.dtype() ||
      !block_metadata_detail::fits(a.ids.dtype(), t.fill_value))
    return Support::No("invalid integer rows, fill value or row mask");
  return Support::Yes();
}
} // namespace infini::ops::rules
