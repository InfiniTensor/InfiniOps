#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <infini/ops/rules/block_metadata_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support update_id_mask(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.ids},
      {&a.previous, &a.mask}, storage);
  if (!ok) return ok;
  if (!a.ids.IsContiguous() || !a.previous.IsContiguous() || !a.mask.IsContiguous() ||
      a.ids.numel() != a.previous.numel() || a.ids.numel() != a.mask.numel() ||
      a.ids.dtype() != a.previous.dtype() || a.mask.dtype() != DataType::kInt8 ||
      !block_metadata_detail::fits(a.ids.dtype(), t.mask_id))
    return Support::No("invalid token snapshot, live mask or id representation");
  return Support::Yes();
}
} // namespace infini::ops::rules
