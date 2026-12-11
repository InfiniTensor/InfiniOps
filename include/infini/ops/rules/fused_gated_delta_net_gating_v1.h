#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
#include <infini/ops/rules/quant_i8_v1.h>
#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support fused_gated_delta_net_gating(const Context &, const Args &args, const Attrs &attrs,
                                     bool require_storage, bool) {
  static_assert(Version == 1, "unsupported delta gating rule version");
  if (args.a.ndim() != 3 || args.b.shape() != args.a.shape() ||
      args.g.shape() != args.a.shape() || args.beta_output.shape() != args.a.shape() ||
      args.a_log.shape() != Tensor::Shape{args.a.size(2)} ||
      args.dt_bias.shape() != Tensor::Shape{args.a.size(2)} ||
      !quant_i8_detail::floating(args.a.dtype()) || args.b.dtype() != args.a.dtype() ||
      args.a_log.dtype() != args.a.dtype() || args.dt_bias.dtype() != args.a.dtype() ||
      args.g.dtype() != DataType::kFloat32 || args.beta_output.dtype() != DataType::kFloat32)
    return Support::No("delta gating requires matching rank-three data, channel parameters and FP32 outputs");
  if (!std::isfinite(attrs.beta) || attrs.beta <= 0 || !std::isfinite(attrs.threshold))
    return Support::No("delta gating beta must be positive and threshold finite");
  const Tensor *reads[] = {&args.a_log, &args.a, &args.b, &args.dt_bias};
  const Tensor *writes[] = {&args.g, &args.beta_output};
  for (const auto *read : reads) {
    auto support = stateful_detail::view(*read, false, require_storage);
    if (!support) return support;
  }
  for (const auto *write : writes) {
    auto support = stateful_detail::view(*write, true, require_storage);
    if (!support) return support;
    for (const auto *read : reads) {
      support = stateful_detail::relationship(*read, *write, require_storage);
      if (!support) return support;
    }
  }
  return stateful_detail::relationship(args.g, args.beta_output, require_storage);
}
} // namespace infini::ops::rules
