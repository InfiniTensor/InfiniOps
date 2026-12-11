#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

#include <cmath>
#include <limits>

namespace infini::ops::rules {

template <unsigned Version, class Args, class Attrs>
Support rotary_cache(const Context &, const Args &args, const Attrs &attrs,
                     bool require_storage, bool) {
  static_assert(Version == 1, "unsupported RotaryCache rule version");
  const auto &out = args.out;
  if (out.ndim() != 2 || !out.size(0) || !out.size(1) || out.size(1) % 2 ||
      !out.IsContiguous() || !std::isfinite(attrs.base) || attrs.base < 1.0 ||
      attrs.base > std::numeric_limits<float>::max())
    return Support::No("RotaryCache requires a nonempty contiguous matrix with even width and finite FP32 base >= 1");
  if (out.dtype() != DataType::kFloat16 && out.dtype() != DataType::kBFloat16 &&
      out.dtype() != DataType::kFloat32)
    return Support::No("RotaryCache requires FP16, BF16 or FP32 output");
  return unary_detail::validate_storage(out, out, require_storage,
                                        unary_detail::Aliasing::ExactInput);
}

} // namespace infini::ops::rules
