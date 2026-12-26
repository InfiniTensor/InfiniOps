#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support silu_and_mul_backward(const Context &, const Args &a, const Attrs &,
                              bool require_storage, bool) {
  static_assert(Version == 1, "unknown packed SiLU backward rule");
  const auto &x = a.input, &dy = a.grad_output, &dx = a.grad_input;
  if (!x.ndim() || x.ndim() != dy.ndim() || x.shape() != dx.shape() ||
      x.dtype() != dy.dtype() || x.dtype() != dx.dtype())
    return Support::No("packed SiLU backward rank, gradient shape or dtype mismatch");
  if (x.size(-1) % 2 || x.size(-1) / 2 != dy.size(-1))
    return Support::No("packed SiLU backward requires equal gate and value widths");
  for (std::size_t i = 0; i + 1 < x.ndim(); ++i)
    if (x.size(i) != dy.size(i))
      return Support::No("packed SiLU backward leading dimensions differ");
  return unary_detail::validate_inputs({&dy, &x}, dx, require_storage);
}
} // namespace infini::ops::rules
