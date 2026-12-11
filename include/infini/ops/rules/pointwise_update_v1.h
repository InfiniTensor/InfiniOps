#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support lerp_scalar(const Context &context, const Args &args, const Attrs &attrs,
                    bool require_storage, bool permits_exact_input_alias) {
  auto input = unary_pointwise<Version>(context, args, attrs, require_storage, permits_exact_input_alias);
  if (!input)
    return input;
  if (args.end.shape() != args.out.shape() || args.end.dtype() != args.out.dtype())
    return Support::No("lerp end and output must match in shape and dtype");
  return unary_detail::validate_storage(args.end, args.out, require_storage, unary_detail::Aliasing::Disjoint);
}

template <unsigned Version, class Args, class Attrs>
Support scaled_ternary(const Context &context, const Args &args, const Attrs &attrs,
                       bool require_storage, bool permits_exact_input_alias) {
  auto input = unary_pointwise<Version>(context, args, attrs, require_storage, permits_exact_input_alias);
  if (!input)
    return input;
  for (const auto *operand : {&args.left, &args.right}) {
    if (operand->shape() != args.out.shape() || operand->dtype() != args.out.dtype())
      return Support::No("pointwise update inputs and output must match in shape and dtype");
    auto relation = unary_detail::validate_storage(*operand, args.out, require_storage,
                                                   unary_detail::Aliasing::Disjoint);
    if (!relation)
      return relation;
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
