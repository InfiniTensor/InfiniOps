#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support clamp_scalar(const Context &ctx, const Args &args, const Attrs &attrs,
                     bool require_storage, bool) {
  static_assert(Version == 1);
  if (args.input.dtype() != DataType::kFloat32 || std::isnan(attrs.lower) || std::isnan(attrs.upper))
    return Support::No("ClampScalar requires FP32 and ordered numeric bounds");
  return unary_pointwise<Version>(ctx, args, attrs, require_storage, false);
}
} // namespace infini::ops::rules
