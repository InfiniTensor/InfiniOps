#pragma once
#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support pad_constant(const Context &, const Args &a, const Attrs &at, bool storage, bool) {
  static_assert(Version == 1, "unsupported constant padding rule");
  const auto rank = a.input.ndim();
  if (!rank || a.out.ndim() != rank || a.input.dtype() != a.out.dtype() ||
      (a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16 &&
       a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kFloat64) ||
      at.padding.size() % 2 || at.padding.size() / 2 > rank)
    return Support::No("constant padding requires equal floating ranks and trailing left/right pairs");
  bool identity = true;
  const auto limit = std::size_t(std::numeric_limits<int64_t>::max());
  for (std::size_t d = 0; d < rank; ++d) {
    const auto pair = rank - 1 - d;
    const auto left = pair < at.padding.size() / 2 ? at.padding[2 * pair] : 0;
    const auto right = pair < at.padding.size() / 2 ? at.padding[2 * pair + 1] : 0;
    const auto size = a.input.size(d);
    if (left < 0 || right < 0 || size > limit || std::size_t(left) > limit - size ||
        std::size_t(right) > limit - size - std::size_t(left) ||
        a.out.size(d) != size + std::size_t(left) + std::size_t(right))
      return Support::No("constant padding has negative extents, overflow or an incorrect output shape");
    identity = identity && !left && !right;
  }
  auto support = stateful_detail::view(a.input, false, storage);
  if (!support) return support;
  support = stateful_detail::view(a.out, true, storage);
  if (!support) return support;
  return stateful_detail::relationship(a.input, a.out, storage, identity);
}
} // namespace infini::ops::rules
