#pragma once
#include <infini/ops/rules/binary_pointwise_v1.h>
#include <infini/ops/rules/scalar_value_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support add(const Context &ctx, const Args &args, const Attrs &attrs,
               bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported Add rule version");
  if (!scalar_detail::floating_storage(args.out.dtype()) &&
      (!scalar_detail::scalar_in_domain(args.out, attrs.alpha) ||
       attrs.alpha != std::trunc(attrs.alpha) || attrs.alpha >= std::ldexp(1.0, 63)))
    return Support::No("integer Add requires a representable integral alpha");
  // Strided destinations may interleave without sharing any element.
  return binary_pointwise<1>(ctx, args, attrs, require_storage, permits_exact_input_alias,
                             /*allow_interleaved=*/true);
}
} // namespace infini::ops::rules
