#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support rms_norm_gate_mul(const Context &, const Args &a, const Attrs &c,
                          bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &input = a.input;
  const auto &weight = a.weight;
  const auto &gate = a.gate;
  const auto &out = a.out;
  auto valid = row_views::validate({&input, &weight, &gate}, {&out}, storage);
  if (!valid) return valid;
  if (!dense({&input, &out}))
    return Support::No("expected contiguous storage for dense views");
  if (!std::isfinite(c.eps) || c.eps < 0 || c.eps > std::numeric_limits<float>::max())
    return Support::No("expected a finite nonnegative FP32 epsilon");
  if (input.ndim() != 2 || !input.size(1) || input.shape() != out.shape() ||
      gate.ndim() != 3 || gate.size(2) != input.size(1) ||
      input.numel() != gate.numel() || gate.stride(2) != 1 ||
      weight.ndim() != 1 || weight.numel() != input.size(1) ||
      input.dtype() != gate.dtype() || input.dtype() != out.dtype())
    return Support::No("expected flattened input rows with a matching three-axis gate");
  return Support::Yes();
}
} // namespace infini::ops::rules
