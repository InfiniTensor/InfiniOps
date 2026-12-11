#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {

template <unsigned Version, class Args, class Attrs>
Support cast(const Context &, const Args &args, const Attrs &, bool require_storage,
             bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported Cast rule version");
  std::size_t input_count = 0, output_count = 0;
  if (!unary_detail::element_count(args.input, input_count) ||
      !unary_detail::element_count(args.out, output_count) || input_count != output_count)
    return Support::No("Cast requires equal and representable element counts");
  return unary_detail::validate_storage(args.input, args.out, require_storage,
      permits_exact_input_alias ? unary_detail::Aliasing::ExactInput
                                : unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
