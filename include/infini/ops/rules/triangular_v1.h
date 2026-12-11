#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support triangular(const Context &context, const Args &args, const Attrs &attrs,
                   bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported triangular rule version");
  std::size_t elements = 0;
  if (args.input.ndim() < 2 ||
      !unary_detail::element_count(args.input, elements))
    return Support::No("triangular requires rank at least two and a representable size");
  return unary_pointwise<1>(context, args, attrs, require_storage,
                            permits_exact_input_alias);
}
} // namespace infini::ops::rules
