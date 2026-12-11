#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support layer_norm(const Context &context, const Args &args, const Attrs &attrs,
                   bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported LayerNorm rule version");
  if (!args.input.ndim() || !args.input.size(-1) ||
      !std::isfinite(attrs.eps) || attrs.eps < 0)
    return Support::No("LayerNorm requires a nonempty last axis and finite nonnegative epsilon");
  const auto width = args.input.size(-1);
  const auto parameter_valid = [&](const Tensor &parameter) {
    return parameter.ndim() == 1 && parameter.size(0) == width &&
           parameter.dtype() == args.input.dtype();
  };
  if (!parameter_valid(args.weight) || (args.bias && !parameter_valid(*args.bias)))
    return Support::No("LayerNorm weight and bias must match the last axis and input dtype");
  auto support = unary_pointwise<1>(context, args, attrs, require_storage,
                                     permits_exact_input_alias);
  if (!support)
    return support;
  support = unary_detail::validate_storage(args.weight, args.out, require_storage,
                                           unary_detail::Aliasing::Disjoint);
  if (!support || !args.bias)
    return support;
  return unary_detail::validate_storage(*args.bias, args.out, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
