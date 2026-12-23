#pragma once
#include <infini/ops/runtime.h>
#include <type_traits>

namespace infini::ops::rules {
// Adapter for the original three-tensor wire schema. Keep its historical
// diagnostics, scalar default and exported entry for existing consumers.
template <unsigned Version, class Args, class Attrs>
Support binary_broadcast(const Context &ctx, const Args &args, const Attrs &attrs,
                         bool execution, bool) {
  static_assert(Version == 1);
  const auto &[lhs, rhs, output] = args;
  double scale = 1.0;
  if constexpr (!std::is_empty_v<Attrs>) {
    const auto &[value] = attrs;
    scale = value;
  }
  return detail::validate_binary_broadcast_f32(ctx, lhs, rhs, output, scale, execution);
}
} // namespace infini::ops::rules
