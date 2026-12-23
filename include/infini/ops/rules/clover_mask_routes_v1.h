#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <infini/ops/rules/clover_block_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support clover_mask_routes(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.ids, &a.live},
      {&a.out}, storage, {{&a.ids, &a.out}});
  if (!ok) return ok;
  if (a.ids.ndim() != 2 || a.ids.shape() != a.out.shape() ||
      !a.ids.IsContiguous() || !a.out.IsContiguous() || !a.live.IsContiguous() ||
      a.ids.size(0) != a.live.numel() || a.live.dtype() != DataType::kInt8 ||
      a.ids.dtype() != a.out.dtype() || t.num_experts < 0 ||
      !clover_detail::fits(a.ids.dtype(), t.num_experts))
    return Support::No("invalid expert routes, sentinel or validity");
  return Support::Yes();
}
} // namespace infini::ops::rules
