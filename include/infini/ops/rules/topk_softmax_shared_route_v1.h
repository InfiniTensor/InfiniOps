#pragma once
#include <infini/ops/detail/dtype.h>
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support topk_softmax_shared_route(const Context &, const Args &a, const Attrs &c,
                                  bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &gating_output = a.gating_output;
  const auto &bias = a.bias;
  const auto &is_padding = a.is_padding;
  const auto &shared_logits = a.shared_logits;
  const auto &topk_weights = a.topk_weights;
  const auto &topk_indices = a.topk_indices;
  const auto &token_expert_indices = a.token_expert_indices;
  auto valid = row_views::validate({&gating_output, (bias ? &*bias : nullptr), (is_padding ? &*is_padding : nullptr), &shared_logits}, {&topk_weights, &topk_indices, &token_expert_indices}, storage);
  if (!valid) return valid;
  if (!dense({(bias ? &*bias : nullptr), (is_padding ? &*is_padding : nullptr), &topk_weights, &topk_indices, &token_expert_indices}))
    return Support::No("expected contiguous storage for dense views");
  if (gating_output.ndim() != 2 || shared_logits.ndim() != 2 ||
      shared_logits.dtype() != gating_output.dtype() || shared_logits.size(1) != 1 ||
      shared_logits.size(0) != gating_output.size(0) || shared_logits.stride(1) != 1 ||
      (gating_output.dtype() != DataType::kFloat16 && gating_output.dtype() != DataType::kBFloat16 &&
       gating_output.dtype() != DataType::kFloat32) || gating_output.stride(1) != 1 ||
      (gating_output.size(0) > 1 && size_t(gating_output.stride(0)) != gating_output.size(1)) ||
      topk_weights.ndim() != 2 || topk_weights.size(0) != gating_output.size(0) ||
      topk_weights.size(1) < 2 || topk_weights.size(1)-1 > gating_output.size(1) ||
      topk_weights.numel() > INT32_MAX || topk_weights.dtype() != DataType::kFloat32 ||
      topk_indices.shape() != topk_weights.shape() || token_expert_indices.shape() != topk_weights.shape() ||
      topk_indices.dtype() != DataType::kInt32 || token_expert_indices.dtype() != DataType::kInt32 ||
      bias || (is_padding && (!detail::is_boolean_dtype(is_padding->dtype()) ||
          is_padding->ndim() != 1 || is_padding->numel() != gating_output.size(0))) ||
      !std::isfinite(c.softcap) || c.softcap < 0 ||
      !std::isfinite(c.min_sum) || c.min_sum < 0 ||
      (c.shared_expert) < INT32_MIN || c.shared_expert > INT32_MAX)
    return Support::No("invalid router layout, optional control or shared route");
  return Support::Yes();
}
} // namespace infini::ops::rules
