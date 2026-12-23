#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support floor_divide_integer_scalar(const Context &ctx, const Args &args,
                                    const Attrs &attrs, bool require_storage,
                                    bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported FloorDivideIntegerScalar rule version");
  if (attrs.divisor <= 0)
    return Support::No("FloorDivideIntegerScalar requires a positive divisor");
  return unary_pointwise<Version>(ctx, args, attrs, require_storage,
                                  permits_exact_input_alias);
}
} // namespace infini::ops::rules
