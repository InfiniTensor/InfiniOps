#pragma once
#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support cat(const Context &, const Args &args, const Attrs &attrs, bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Cat rule version");
  if (args.inputs.empty() || !args.out.ndim() ||
      args.out.ndim() > static_cast<std::size_t>(std::numeric_limits<int64_t>::max()))
    return Support::No("Cat requires a nonempty tensor list and positive rank");
  const auto rank = static_cast<int64_t>(args.out.ndim());
  if (attrs.dim < -rank || attrs.dim >= rank)
    return Support::No("Cat axis is outside the output rank");
  const auto axis = static_cast<std::size_t>(attrs.dim < 0 ? attrs.dim + rank : attrs.dim);
  std::size_t total = 0;
  auto support = stateful_detail::view(args.out, true, require_storage);
  if (!support) return support;
  for (const auto &input : args.inputs) {
    if (input.ndim() != args.out.ndim() || input.dtype() != args.out.dtype())
      return Support::No("Cat inputs must match output rank and dtype");
    for (std::size_t i = 0; i < input.ndim(); ++i)
      if (i != axis && input.size(i) != args.out.size(i))
        return Support::No("Cat dimensions differ outside the concatenation axis");
    if (input.size(axis) > std::numeric_limits<std::size_t>::max() - total)
      return Support::No("Cat axis extent overflows");
    total += input.size(axis);
    support = stateful_detail::view(input, false, require_storage);
    if (!support) return support;
    support = stateful_detail::relationship(input, args.out, require_storage);
    if (!support) return support;
  }
  return total == args.out.size(axis) ? Support::Yes()
      : Support::No("Cat output axis does not equal the sum of input axes");
}
} // namespace infini::ops::rules
