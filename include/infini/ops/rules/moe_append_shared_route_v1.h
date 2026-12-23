#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support moe_append_shared_route(const Context &, const Args &a, const Attrs &c,
                                bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &topk_weights = a.topk_weights;
  const auto &topk_ids = a.topk_ids;
  const auto &shared_weight = a.shared_weight;
  const auto &out_weights = a.out_weights;
  const auto &out_ids = a.out_ids;
  auto valid = row_views::validate({&topk_weights, &topk_ids, &shared_weight}, {&out_weights, &out_ids}, storage);
  if (!valid) return valid;
  if (!dense({&topk_weights, &topk_ids, &shared_weight, &out_weights, &out_ids}))
    return Support::No("expected contiguous storage for dense views");
  if (topk_weights.ndim() != 2 || topk_ids.shape() != topk_weights.shape() ||
      topk_weights.dtype() != DataType::kFloat32 || out_weights.dtype() != DataType::kFloat32 ||
      (topk_ids.dtype() != DataType::kInt32 && topk_ids.dtype() != DataType::kInt64) ||
      topk_ids.dtype() != out_ids.dtype() || shared_weight.dtype() == DataType::kInt32 ||
      shared_weight.dtype() == DataType::kInt64 || shared_weight.numel() != topk_ids.size(0) ||
      out_weights.ndim() != 2 || out_ids.shape() != out_weights.shape() ||
      out_ids.size(0) != topk_ids.size(0) || topk_ids.size(1) == SIZE_MAX ||
      out_ids.size(1) != topk_ids.size(1)+1 || c.shared_expert == INT64_MIN ||
      (out_ids.dtype() == DataType::kInt32 && (c.shared_expert > INT32_MAX || c.shared_expert < INT32_MIN)))
    return Support::No("incompatible weights, expert indices or shared expert id");
  return Support::Yes();
}
} // namespace infini::ops::rules
