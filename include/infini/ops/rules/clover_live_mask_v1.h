#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <infini/ops/rules/clover_block_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support clover_live_mask(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.ids},
      {&a.previous, &a.live}, storage);
  if (!ok) return ok;
  if (!a.ids.IsContiguous() || !a.previous.IsContiguous() || !a.live.IsContiguous() ||
      a.ids.numel() != a.previous.numel() || a.ids.numel() != a.live.numel() ||
      a.ids.dtype() != a.previous.dtype() || a.live.dtype() != DataType::kInt8 ||
      !clover_detail::fits(a.ids.dtype(), t.mask_id))
    return Support::No("invalid token snapshot, live mask or id representation");
  return Support::Yes();
}
} // namespace infini::ops::rules
