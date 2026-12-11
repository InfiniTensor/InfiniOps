#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support binary_pointwise(const Context &, const Args &args, const Attrs &,
                         bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported binary pointwise rule version");
  const auto &input = args.input;
  const auto &other = args.other;
  const auto &out = args.out;
  if (input.dtype() != out.dtype() || other.dtype() != out.dtype())
    return Support::No("binary pointwise tensor dtypes must match");
  if (out.ndim() != std::max(input.ndim(), other.ndim()))
    return Support::No("binary pointwise output rank must match the broadcasted rank");
  const auto left_pad = out.ndim() - input.ndim();
  const auto right_pad = out.ndim() - other.ndim();
  for (std::size_t i = 0; i < out.ndim(); ++i) {
    const auto a = i < left_pad ? 1 : input.size(i - left_pad);
    const auto b = i < right_pad ? 1 : other.size(i - right_pad);
    if ((a != b && a != 1 && b != 1) || out.size(i) != (a == 1 ? b : a))
      return Support::No("binary pointwise operands do not broadcast to the output shape");
  }
  std::size_t elements = 0;
  if (!unary_detail::element_count(out, elements))
    return Support::No("binary pointwise element count exceeds indexing range");
  const auto aliasing = permits_exact_input_alias ? unary_detail::Aliasing::ExactInput
                                                  : unary_detail::Aliasing::Disjoint;
  auto valid = unary_detail::validate_storage(input, out, require_storage, aliasing);
  if (!valid)
    return valid;
  return unary_detail::validate_storage(other, out, require_storage, aliasing);
}
} // namespace infini::ops::rules
