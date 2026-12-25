#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support update_sliding_window(const Context &, const Args &a, const Attrs &c,
                           bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &history = a.history;
  const auto &ids = a.ids;
  const auto &init_indices = a.init_indices;
  const auto &final_indices = a.final_indices;
  auto valid = row_views::validate({&ids, &init_indices, &final_indices}, {&history}, storage);
  if (!valid) return valid;
  if (!dense({&history, &ids, &init_indices, &final_indices}))
    return Support::No("expected contiguous storage for dense views");
  if (history.ndim() != 2 || history.dtype() != DataType::kInt64 ||
      ids.ndim() != 1 || ids.dtype() != DataType::kInt64 || c.sequence <= 0 ||
      ids.numel() % c.sequence || !indices(init_indices, ids.numel() / c.sequence) ||
      !indices(final_indices, init_indices.numel()) || init_indices.dtype() != final_indices.dtype())
    return Support::No("incompatible history, token sequence or slot indices");
  return Support::Yes();
}
} // namespace infini::ops::rules
