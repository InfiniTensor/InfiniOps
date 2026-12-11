#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support resize_bilinear2d(const Context &, const Args &a, const Attrs &at, bool storage, bool) {
  static_assert(Version == 1, "unsupported bilinear interpolation rule");
  if (a.input.ndim() != 4 || a.out.ndim() != 4 || a.input.dtype() != a.out.dtype() ||
      (a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16 &&
       a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kFloat64) ||
      a.input.size(0) != a.out.size(0) || a.input.size(1) != a.out.size(1))
    return Support::No("bilinear interpolation requires equal N,C floating NCHW tensors");
  for (std::size_t d = 0; d < 4; ++d)
    if (!a.input.size(d) || !a.out.size(d) ||
        a.input.size(d) > std::size_t(std::numeric_limits<int64_t>::max()) ||
        a.out.size(d) > std::size_t(std::numeric_limits<int64_t>::max()))
      return Support::No("bilinear interpolation requires nonempty, bounded tensor dimensions");
  for (const auto *scale : {&at.scales_h, &at.scales_w})
    if (*scale && (!std::isfinite(**scale) || **scale <= 0))
      return Support::No("bilinear interpolation scales must be finite and positive when provided");
  auto support = stateful_detail::view(a.input, false, storage);
  if (!support) return support;
  support = stateful_detail::view(a.out, true, storage);
  if (!support) return support;
  return stateful_detail::relationship(a.input, a.out, storage);
}
} // namespace infini::ops::rules
