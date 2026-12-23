#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support hc_combine_weighted(const Context &, const Args &a, const Attrs &c,
                            bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &hyper_input = a.hyper_input;
  const auto &block_output = a.block_output;
  const auto &injection_weight = a.injection_weight;
  const auto &out = a.out;
  auto valid = row_views::validate({&hyper_input, &block_output, &injection_weight}, {&out}, storage);
  if (!valid) return valid;
  if (!dense({&hyper_input, &block_output, &injection_weight, &out}))
    return Support::No("expected contiguous storage for dense views");
  if (!same_dtype(hyper_input.dtype(), {&block_output, &injection_weight, &out}))
    return Support::No("inconsistent floating point types");
  if (c.hidden_size <= 0 || c.hc_count <= 0 || size_t(c.hc_count) > SIZE_MAX / size_t(c.hidden_size))
    return Support::No("invalid group count or hidden width");
  const size_t hidden = c.hidden_size, groups = c.hc_count, width = hidden * groups;
  if (!hyper_input.ndim() || hyper_input.size(-1) != width ||
      !rows(block_output, hyper_input.numel() / width, hidden) ||
      !rows(injection_weight, hyper_input.numel() / width, groups) ||
      out.shape() != hyper_input.shape())
    return Support::No("incompatible residual shape or group width");
  return Support::Yes();
}
} // namespace infini::ops::rules
