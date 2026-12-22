#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support single_axis(const Context &ctx, const Args &args, const Attrs &attrs,
                    bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported axis rule");
  if (attrs.axis < 0 || static_cast<std::size_t>(attrs.axis) >= args.input.ndim())
    return Support::No("axis outside tensor rank");
  return unary_pointwise<Version>(ctx, args, attrs, require_storage, permits_exact_input_alias);
}
} // namespace infini::ops::rules
