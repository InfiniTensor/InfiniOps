#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support masked_fill_scalar(const Context &, const Args &args, const Attrs &,
                           bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1);
  const auto &input = args.input;
  const auto &mask = args.mask;
  const auto &out = args.out;
  const auto dtype = input.dtype();
  if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
       dtype != DataType::kFloat32 && dtype != DataType::kFloat64) ||
      dtype != out.dtype() || mask.dtype() != DataType::kBool)
    return Support::No("MaskedFill requires matching floating input/output and a boolean mask");
  if (out.ndim() != std::max(input.ndim(), mask.ndim()))
    return Support::No("MaskedFill output rank must match its broadcasted rank");
  const auto input_pad = out.ndim() - input.ndim();
  const auto mask_pad = out.ndim() - mask.ndim();
  for (std::size_t i = 0; i < out.ndim(); ++i) {
    const auto a = i < input_pad ? 1 : input.size(i - input_pad);
    const auto b = i < mask_pad ? 1 : mask.size(i - mask_pad);
    if ((a != b && a != 1 && b != 1) || out.size(i) != (a == 1 ? b : a))
      return Support::No("MaskedFill operands do not broadcast to the output shape");
  }
  const auto aliasing = permits_exact_input_alias ? unary_detail::Aliasing::ExactInput
                                                  : unary_detail::Aliasing::Disjoint;
  auto valid = unary_detail::validate_storage(input, out, require_storage, aliasing);
  if (!valid) return valid;
  return unary_detail::validate_storage(mask, out, require_storage, unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
