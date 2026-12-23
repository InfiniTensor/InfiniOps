#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support fused_qk_rms_norm(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.q, &a.kv, &a.q_weight, &a.kv_weight},
      {&a.q_output, &a.kv_output}, storage);
  if (!ok) return ok;
  if (!std::isfinite(t.eps) || t.eps < 0 || a.q.ndim() != 3 ||
      a.kv.ndim() != 3 || a.q.size(0) != a.kv.size(0))
    return Support::No("expected Q and KV of equal token counts and finite nonnegative epsilon");
  const auto valid = [&](const Tensor &x, const Tensor &weight, const Tensor &out) {
    return x.size(1) && x.size(2) && x.stride(2) == 1 &&
           out.shape() == x.shape() && out.stride(2) == 1 &&
           weight.ndim() == 1 && weight.size(0) == x.size(2) && weight.stride(0) == 1 &&
           x.dtype() == a.q.dtype() && out.dtype() == x.dtype() && weight.dtype() == x.dtype();
  };
  if (!valid(a.q, a.q_weight, a.q_output) || !valid(a.kv, a.kv_weight, a.kv_output))
    return Support::No("incompatible Q/KV scale vector, output, stride or dtype");
  return Support::Yes();
}
} // namespace infini::ops::rules
