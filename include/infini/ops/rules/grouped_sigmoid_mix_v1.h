#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support grouped_sigmoid_mix(const Context &, const Args &a, const Attrs &c,
                      bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &up = a.up;
  const auto &normed = a.normed;
  const auto &inject_logits = a.inject_logits;
  const auto &mixed_out = a.mixed_out;
  const auto &inject_out = a.inject_out;
  auto valid = row_views::validate({&up, &normed, &inject_logits}, {&mixed_out, &inject_out}, storage);
  if (!valid) return valid;
  if (!dense({&up, &normed, &mixed_out, &inject_out}))
    return Support::No("expected contiguous storage for dense views");
  if (!same_dtype(up.dtype(), {&normed, &inject_logits, &mixed_out, &inject_out}))
    return Support::No("inconsistent floating point types");
  if (c.hidden_size <= 0 || c.groups <= 0 || size_t(c.groups) > SIZE_MAX / size_t(c.hidden_size))
    return Support::No("invalid group count or hidden width");
  const size_t hidden = c.hidden_size, groups = c.groups, width = hidden * groups;
  if (!up.ndim() || up.size(-1) != width || normed.shape() != up.shape() ||
      inject_logits.ndim() != up.ndim() || !pitched(inject_logits) ||
      !rows(inject_logits, up.numel() / width, groups) ||
      !rows(inject_out, up.numel() / width, groups) ||
      !rows(mixed_out, up.numel() / width, hidden))
    return Support::No("incompatible group widths or injection row pitch");
  return Support::Yes();
}
} // namespace infini::ops::rules
