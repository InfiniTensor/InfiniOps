#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <infini/ops/rules/block_metadata_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support block_history_attention(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.q, &a.k, &a.v, &a.state, &a.indices, &a.valid, &a.logit_scale, &a.history_bias, &a.history_scale},
      {&a.out}, storage);
  if (!ok) return ok;
  if (t.reference_count <= 0) return Support::No("expected positive reference count");
  if (a.q.ndim() != 4 || a.k.ndim() != 4 || a.v.ndim() != 4 ||
      a.q.size(0) != 1 || a.k.size(0) != 1 || a.v.size(0) != 1 ||
      !block_metadata_detail::block(a.indices, a.valid, t.block_size, a.q.size(1)) ||
      a.v.size(1) != a.q.size(1) || a.k.size(1) != a.q.size(1))
    return Support::No("expected one packed batch and valid block metadata");
  const auto heads = a.v.size(2);
  if (!heads || !a.q.size(2) || !a.k.size(2) || heads % a.q.size(2) || heads % a.k.size(2) ||
      !a.q.size(3) || !a.v.size(3) || a.k.size(3) != a.q.size(3) ||
      !block_metadata_detail::reduced(a.q.dtype()) || a.k.dtype() != a.q.dtype() ||
      a.v.dtype() != a.q.dtype() || a.out.dtype() != a.q.dtype() ||
      a.out.shape() != a.v.shape() || a.state.ndim() != 4 || a.state.size(1) != heads ||
      a.state.size(2) != a.v.size(3) || a.state.size(3) != a.q.size(3) ||
      a.state.dtype() != DataType::kFloat32)
    return Support::No("invalid grouped projections or state pool");
  for (const auto *x : {&a.history_bias, &a.history_scale, &a.logit_scale})
    if (x->ndim() != 1 || x->size(0) != heads || !x->IsContiguous() ||
        (x->dtype() != a.q.dtype() && x->dtype() != DataType::kFloat32))
      return Support::No("expected one contiguous scalar per value head");
  return Support::Yes();
}
} // namespace infini::ops::rules
