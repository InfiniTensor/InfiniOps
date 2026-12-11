#pragma once
#include <infini/ops/rules/quant_i8_v1.h>
#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support moe_fused_gate(const Context &, const Args &args, const Attrs &attrs,
                       bool require_storage, bool) {
  static_assert(Version == 1, "unsupported grouped MoE gate rule version");
  if (args.input.ndim() != 2 || args.weights.ndim() != 2 ||
      !quant_i8_detail::floating(args.input.dtype()) ||
      args.weights.dtype() != DataType::kFloat32 || args.indices.dtype() != DataType::kInt32 ||
      args.bias.dtype() != DataType::kFloat32 ||
      args.weights.size(0) != args.input.size(0) || args.indices.shape() != args.weights.shape() ||
      args.bias.shape() != Tensor::Shape{args.input.size(1)})
    return Support::No("grouped MoE gate requires floating logits, FP32 weights/bias and I32 IDs");
  const auto experts = args.input.size(1), k = args.weights.size(1);
  if (attrs.groups <= 0 || attrs.selected_groups <= 0 || attrs.shared < 0 ||
      !experts || experts % attrs.groups || experts / attrs.groups < 2 ||
      attrs.selected_groups > attrs.groups || static_cast<std::uint64_t>(attrs.shared) >= k ||
      k - attrs.shared > static_cast<std::size_t>(attrs.selected_groups) * (experts / attrs.groups) ||
      !std::isfinite(attrs.scale) || attrs.scale <= 0)
    return Support::No("grouped MoE gate counts or routed scaling are invalid");
  // Shared expert IDs start immediately after the routed expert space.
  const auto index_limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  if (experts > index_limit || static_cast<std::size_t>(attrs.shared) > index_limit - experts)
    return Support::No("grouped MoE gate expert indices exceed signed int32");
  std::size_t elements = 0;
  for (const auto *tensor : {&args.input, &args.weights, &args.indices, &args.bias})
    if (!unary_detail::element_count(*tensor, elements))
      return Support::No("grouped MoE gate element count overflows");
  for (const auto *output : {&args.weights, &args.indices})
    for (const auto *input : {&args.input, &args.bias}) {
      auto support = unary_detail::validate_storage(*input, *output, require_storage,
                                                   unary_detail::Aliasing::Disjoint);
      if (!support) return support;
    }
  return unary_detail::validate_storage(args.weights, args.indices, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
