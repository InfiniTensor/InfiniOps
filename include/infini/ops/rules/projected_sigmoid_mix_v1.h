#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support projected_sigmoid_mix(const Context &, const Args &a, const Attrs &c,
                   bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &down = a.down;
  const auto &weight = a.weight;
  const auto &normed = a.normed;
  const auto &inject_logits = a.inject_logits;
  const auto &mixed_out = a.mixed_out;
  const auto &inject_out = a.inject_out;
  auto valid = row_views::validate({&down, &weight, &normed, &inject_logits}, {&mixed_out, &inject_out}, storage);
  if (!valid) return valid;
  if (!dense({&weight, &normed, &mixed_out, &inject_out}))
    return Support::No("expected contiguous storage for dense views");
  if (!same_dtype(down.dtype(), {&weight, &normed, &inject_logits, &mixed_out, &inject_out}))
    return Support::No("inconsistent floating point types");
  if (c.hidden_size <= 0 || c.groups <= 0 || size_t(c.groups) > SIZE_MAX / size_t(c.hidden_size))
    return Support::No("invalid group count or hidden width");
  const size_t hidden = c.hidden_size, groups = c.groups, width = hidden * groups;
  if (down.ndim() < 2 || !down.size(-1) || !pitched(down) ||
      weight.ndim() != 2 || weight.size(0) != width || weight.size(1) != down.size(-1) ||
      inject_logits.ndim() < 2 || !pitched(inject_logits) || normed.ndim() < 2)
    return Support::No("invalid projection weight or activation pitch");
  const auto count = down.numel() / down.size(-1);
  if (!rows(normed, count, width) || !rows(inject_logits, count, groups) ||
      !rows(inject_out, count, groups) || !rows(mixed_out, count, hidden))
    return Support::No("incompatible projection output or injection shape");
  return Support::Yes();
}
} // namespace infini::ops::rules
