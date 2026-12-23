#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support fused_qk_norm(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.q_weight, &a.k_weight},
      {&a.qkv}, storage);
  if (!ok) return ok;
  const auto &qkv = a.qkv;
  if (qkv.ndim() != 2 || qkv.stride(1) != 1 || t.head_dim <= 0 ||
      t.num_heads_q <= 0 || t.num_heads_k <= 0 || t.num_heads_v < 0 ||
      !std::isfinite(t.eps) || t.eps < 0)
    return Support::No("invalid packed QKV layout, head count or epsilon");
  const auto width = static_cast<std::uint64_t>(t.head_dim);
  auto heads = qkv.size(1) / width;
  if (qkv.size(1) % width || static_cast<std::uint64_t>(t.num_heads_q) > heads ||
      static_cast<std::uint64_t>(t.num_heads_k) > (heads -= t.num_heads_q) ||
      static_cast<std::uint64_t>(t.num_heads_v) != heads - t.num_heads_k)
    return Support::No("packed QKV width does not match the head counts");
  for (const auto *weight : {&a.q_weight, &a.k_weight})
    if (weight->ndim() != 1 || weight->size(0) != width ||
        weight->stride(0) != 1 || weight->dtype() != qkv.dtype())
      return Support::No("Q and K require matching, contiguous scale vectors");
  return Support::Yes();
}
} // namespace infini::ops::rules
