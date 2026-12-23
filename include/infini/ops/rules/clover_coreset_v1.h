#pragma once
#include <infini/ops/rules/multi_view_v1.h>


namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support clover_coreset(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.logits},
      {&a.out}, storage);
  if (!ok) return ok;
  if (a.logits.ndim() != 2 || a.logits.shape() != a.out.shape() ||
      a.logits.dtype() != a.out.dtype() || !a.logits.IsContiguous() || !a.out.IsContiguous() ||
      t.top_k <= 0 || static_cast<std::uint64_t>(t.top_k) > a.logits.size(1) ||
      t.block_size <= 0 || a.logits.size(0) % t.block_size || !(t.top_p > 0 && t.top_p <= 1))
    return Support::No("invalid coreset block, top-k or routing mass");
  return Support::Yes();
}
} // namespace infini::ops::rules
