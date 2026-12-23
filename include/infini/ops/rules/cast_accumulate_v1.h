#pragma once
#include <infini/ops/rules/cast_v1.h>
namespace infini::ops::rules {
template <unsigned V, class Args, class Attrs>
Support cast_accumulate(const Context& ctx, const Args& a, const Attrs& attrs, bool storage, bool) {
  static_assert(V==1);
  if (a.input.shape()!=a.out.shape() || a.out.dtype()!=DataType::kFloat32 ||
      (a.input.dtype()!=DataType::kFloat16 && a.input.dtype()!=DataType::kBFloat16))
    return Support::No("CastAccumulate expects same-shape FP16/BF16 source and FP32 accumulator");
  return cast<V>(ctx, a, attrs, storage, false);
}
}
