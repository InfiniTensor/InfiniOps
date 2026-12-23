#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support moe_decode_dense(const Context &, const Args &a, const Attrs &,
                         bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &hidden = a.hidden;
  const auto &w13 = a.w13;
  const auto &w2 = a.w2;
  const auto &topk_weights = a.topk_weights;
  const auto &topk_ids = a.topk_ids;
  const auto &out = a.out;
  auto valid = row_views::validate({&hidden, &w13, &w2, &topk_weights, &topk_ids}, {&out}, storage);
  if (!valid) return valid;
  if (!dense({&hidden, &w13, &w2, &topk_weights, &topk_ids, &out}))
    return Support::No("expected contiguous storage for dense views");
  if (hidden.ndim() != 2 || !hidden.size(1) || out.shape() != hidden.shape() ||
      (hidden.dtype() != DataType::kFloat16 && hidden.dtype() != DataType::kBFloat16) ||
      !same_dtype(hidden.dtype(), {&w13, &w2, &out}) ||
      w13.ndim() != 3 || w2.ndim() != 3 || w13.size(0) != w2.size(0) ||
      w13.size(2) != hidden.size(1) || w2.size(1) != hidden.size(1) ||
      !w2.size(2) || w2.size(2) > SIZE_MAX/2 || w13.size(1) != 2*w2.size(2) ||
      topk_weights.ndim() != 2 || topk_ids.shape() != topk_weights.shape() ||
      topk_ids.size(0) != hidden.size(0) || !topk_ids.size(1) ||
      topk_ids.dtype() != DataType::kInt32 || topk_weights.dtype() != DataType::kFloat32 ||
      topk_ids.numel() > SIZE_MAX / w2.size(2) / hidden.element_size())
    return Support::No("incompatible packed projection, route or workspace geometry");
  return Support::Yes();
}
} // namespace infini::ops::rules
