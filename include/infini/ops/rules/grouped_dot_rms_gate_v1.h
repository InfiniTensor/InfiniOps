#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support grouped_dot_rms_gate(const Context &, const Args &a, const Attrs &c,
                 bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &key = a.key;
  const auto &value = a.value;
  const auto &hidden = a.hidden;
  const auto &norm_key_w = a.norm_key_w;
  const auto &norm_query_w = a.norm_query_w;
  const auto &norm_conv_w = a.norm_conv_w;
  const auto &gated = a.gated;
  const auto &normed = a.normed;
  auto valid = row_views::validate({&key, &value, &hidden, &norm_key_w, &norm_query_w, &norm_conv_w}, {&gated, &normed}, storage);
  if (!valid) return valid;
  if (!dense({&hidden, &norm_key_w, &norm_query_w, &norm_conv_w, &gated, &normed}))
    return Support::No("expected contiguous storage for dense views");
  if (!same_dtype(key.dtype(), {&value, &hidden, &norm_key_w, &norm_query_w, &norm_conv_w, &gated, &normed}))
    return Support::No("inconsistent floating point types");
  if (!std::isfinite(c.eps) || c.eps < 0 || c.eps > std::numeric_limits<float>::max())
    return Support::No("expected a finite nonnegative FP32 epsilon");
  if (hidden.ndim() != 2 || !hidden.size(1) || key.shape() != hidden.shape() ||
      value.ndim() != 2 || !value.size(1) || value.size(0) != hidden.size(0) ||
      hidden.size(1) % value.size(1) || gated.shape() != hidden.shape() ||
      normed.shape() != hidden.shape() || key.stride(1) != 1 || value.stride(1) != 1)
    return Support::No("incompatible gate, key or value matrix");
  for (auto *v : {&norm_key_w, &norm_query_w, &norm_conv_w})
    if (v->ndim() != 1 || v->numel() != hidden.size(1))
      return Support::No("gate norm weight must match hidden width");
  return Support::Yes();
}
} // namespace infini::ops::rules
