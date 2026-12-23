#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support grouped_rms_norm(const Context &, const Args &a, const Attrs &c,
                         bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &input = a.input;
  const auto &weight = a.weight;
  const auto &out = a.out;
  auto valid = row_views::validate({&input, &weight}, {&out}, storage);
  if (!valid) return valid;
  if (!dense({&input, &weight, &out}))
    return Support::No("expected contiguous storage for dense views");
  if (!same_dtype(input.dtype(), {&weight, &out}))
    return Support::No("inconsistent floating point types");
  if (!std::isfinite(c.eps) || c.eps < 0 || c.eps > std::numeric_limits<float>::max())
    return Support::No("expected a finite nonnegative FP32 epsilon");
  if (!input.ndim() || !input.size(-1) || c.group_size <= 0 ||
      input.size(-1) % c.group_size || input.shape() != out.shape() ||
      weight.ndim() != 1 || weight.numel() != input.size(-1))
    return Support::No("expected a last axis divisible into groups and a matching weight");
  return Support::Yes();
}
} // namespace infini::ops::rules
