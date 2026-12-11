#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
namespace infini::ops::rules {
template<unsigned Version, class Args, class Attrs>
Support mse(const Context &ctx, const Args &a, const Attrs &attrs, bool storage, bool) {
  static_assert(Version == 1, "unsupported MSE rule");
  const auto dtype = a.input.dtype();
  if (attrs.reduction < 0 || attrs.reduction > 2 ||
      (dtype != DataType::kFloat32 && dtype != DataType::kBFloat16) ||
      a.target.dtype() != a.input.dtype() || a.out.dtype() != a.input.dtype() ||
      a.target.shape() != a.input.shape() || a.input.device() != ctx.device ||
      a.target.device() != ctx.device || a.out.device() != ctx.device ||
      (a.grad && a.grad->device() != ctx.device)) return Support::No("MSE requires matching FP32 or BF16 inputs on one device and valid reduction");
  if (a.grad && (a.grad->dtype() != a.input.dtype() ||
      (attrs.reduction == 0 ? a.grad->shape() != a.input.shape() : a.grad->ndim() != 0)))
    return Support::No("MSE gradient shape or dtype mismatch");
  if (a.grad ? a.out.shape() != a.input.shape() :
      (attrs.reduction == 0 ? a.out.shape() != a.input.shape() : a.out.ndim() != 0))
    return Support::No("MSE output shape mismatch");
  for (const auto *t : {&a.input, &a.target}) {
    auto s = stateful_detail::view(*t, false, storage); if (!s) return s;
    s = stateful_detail::relationship(*t, a.out, storage); if (!s) return s;
  }
  if (a.grad) {
    auto s = stateful_detail::view(*a.grad, false, storage); if (!s) return s;
    s = stateful_detail::relationship(*a.grad, a.out, storage); if (!s) return s;
  }
  return stateful_detail::view(a.out, true, storage);
}
}
