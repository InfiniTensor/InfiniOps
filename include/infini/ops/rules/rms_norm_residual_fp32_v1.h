#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
#include <cmath>
#include <limits>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support rms_norm_residual_fp32(const Context &context, const Args &a, const Attrs &attrs,
                               bool storage, bool) {
  static_assert(Version == 1, "unsupported FP32 residual RMSNorm version");
  const auto floating = [](DataType type) {
    return type == DataType::kFloat16 || type == DataType::kBFloat16 || type == DataType::kFloat32;
  };
  if (a.input.ndim() != 2 || !a.input.size(1) || a.residual.shape() != a.input.shape() ||
      a.out.shape() != a.input.shape() || a.residual_out.shape() != a.input.shape() ||
      a.weight.ndim() != 1 || a.weight.size(0) != a.input.size(1) ||
      (a.post_residual && a.post_residual->shape() != a.input.shape()) ||
      !floating(a.input.dtype()) || !floating(a.residual.dtype()) || !floating(a.weight.dtype()) ||
      (a.post_residual && !floating(a.post_residual->dtype())) || a.out.dtype() != a.input.dtype() ||
      (a.residual_out.dtype() != a.input.dtype() && a.residual_out.dtype() != DataType::kFloat32) ||
      !std::isfinite(attrs.eps) || attrs.eps < 0 || attrs.eps > std::numeric_limits<float>::max() ||
      (attrs.eps > 0 && static_cast<float>(attrs.eps) == 0))
    return Support::No("FP32 residual RMSNorm shape, dtype or epsilon is invalid");
  const Tensor *reads[] = {&a.input, &a.residual, &a.weight,
                            a.post_residual ? &*a.post_residual : nullptr};
  const Tensor *writes[] = {&a.out, &a.residual_out};
  for (const auto *tensor : reads) {
    if (!tensor) continue;
    if (tensor->device() != context.device || !tensor->IsContiguous())
      return Support::No("FP32 residual RMSNorm requires contiguous inputs on context device");
    auto valid = stateful_detail::view(*tensor, false, storage);
    if (!valid) return valid;
  }
  for (std::size_t i = 0; i < 2; ++i) {
    if (writes[i]->device() != context.device || !writes[i]->IsContiguous())
      return Support::No("FP32 residual RMSNorm requires contiguous outputs on context device");
    auto valid = stateful_detail::view(*writes[i], true, storage);
    if (!valid) return valid;
    for (const auto *read : reads) {
      if (!read) continue;
      valid = stateful_detail::relationship(*read, *writes[i], storage);
      if (!valid) return valid;
    }
    for (std::size_t j = 0; j < i; ++j) {
      valid = stateful_detail::relationship(*writes[j], *writes[i], storage);
      if (!valid) return valid;
    }
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
