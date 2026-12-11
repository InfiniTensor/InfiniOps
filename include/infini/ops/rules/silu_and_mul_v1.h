#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support silu_and_mul(const Context &, const Args &args, const Attrs &,
                     bool require_storage, bool) {
  static_assert(Version == 1, "unsupported fused SiLU rule version");
  const auto &input = args.input;
  const auto &out = args.out;
  if (!out.ndim() || input.ndim() != out.ndim() || input.dtype() != out.dtype())
    return Support::No("fused SiLU input/output rank or dtype mismatch");
  if (input.size(-1) % 2 || input.size(-1) / 2 != out.size(-1))
    return Support::No("fused SiLU requires two equal input halves");
  for (std::size_t i = 0; i + 1 < out.ndim(); ++i)
    if (input.size(i) != out.size(i))
      return Support::No("fused SiLU leading dimensions must match");
  return unary_detail::validate_storage(input, out, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
