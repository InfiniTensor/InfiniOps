#pragma once
#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::rules {
namespace sampling_detail {
inline bool floating(DataType type) {
  return type == DataType::kFloat16 || type == DataType::kBFloat16 ||
         type == DataType::kFloat32 || type == DataType::kFloat64;
}
inline bool index(DataType type) {
  return type == DataType::kInt32 || type == DataType::kInt64;
}
} // namespace sampling_detail

template <unsigned Version, class Args, class Attrs>
Support top_k_top_p_sampling(const Context &, const Args &a, const Attrs &,
                             bool storage, bool) {
  static_assert(Version == 1, "unsupported top-k/top-p sampling rule");
  if (a.logits.ndim() != 2 || !a.logits.size(1) || a.out.ndim() != 1 ||
      !sampling_detail::floating(a.logits.dtype()) || !sampling_detail::index(a.out.dtype()) ||
      a.top_k.shape() != a.out.shape() || a.top_p.shape() != a.out.shape() ||
      !sampling_detail::index(a.top_k.dtype()) || !sampling_detail::floating(a.top_p.dtype()))
    return Support::No("sampling requires floating matrix logits, row controls, and integer vector output");
  if (a.indices ? a.indices->shape() != a.out.shape() || a.indices->dtype() != a.out.dtype()
                : a.logits.size(0) != a.out.size(0) || a.out.dtype() != DataType::kInt32)
    return Support::No("sampling row selection or output dtype differs");
  if (a.offset && *a.offset < 0)
    return Support::No("sampling offset must be nonnegative");
  const bool has_rows = a.out.size(0) != 0;
  for (const auto *view : {&a.logits, &a.top_k, &a.top_p, a.indices ? &*a.indices : nullptr}) {
    if (!view) continue;
    auto support = stateful_detail::view(*view, false, storage && has_rows);
    if (!support) return support;
    if (view->device() == a.out.device()) {
      support = stateful_detail::relationship(*view, a.out, storage && has_rows);
      if (!support) return support;
    }
  }
  return stateful_detail::view(a.out, true, storage);
}
} // namespace infini::ops::rules
