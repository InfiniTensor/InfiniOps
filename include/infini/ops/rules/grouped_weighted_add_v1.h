#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support grouped_weighted_add(const Context &, const Args &a, const Attrs &c,
                            bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &residual = a.residual;
  const auto &block_output = a.block_output;
  const auto &injection_weight = a.injection_weight;
  const auto &out = a.out;
  auto valid = row_views::validate({&residual, &block_output, &injection_weight}, {&out}, storage);
  if (!valid) return valid;
  if (!dense({&residual, &block_output, &injection_weight, &out}))
    return Support::No("expected contiguous storage for dense views");
  if (!same_dtype(residual.dtype(), {&block_output, &injection_weight, &out}))
    return Support::No("inconsistent floating point types");
  if (c.hidden_size <= 0 || c.groups <= 0 || size_t(c.groups) > SIZE_MAX / size_t(c.hidden_size))
    return Support::No("invalid group count or hidden width");
  const size_t hidden = c.hidden_size, groups = c.groups, width = hidden * groups;
  if (!residual.ndim() || residual.size(-1) != width ||
      !rows(block_output, residual.numel() / width, hidden) ||
      !rows(injection_weight, residual.numel() / width, groups) ||
      out.shape() != residual.shape())
    return Support::No("incompatible residual shape or group width");
  return Support::Yes();
}
} // namespace infini::ops::rules
