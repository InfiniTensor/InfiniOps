#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support addmm_qkv(const Context &, const Args &a, const Attrs &,
                  bool require_storage, bool) {
  static_assert(Version == 1, "unsupported AddmmQkv rule version");
  if (a.bias.ndim() != 1 || a.input.ndim() != 2 || a.other.ndim() != 2 ||
      a.q.ndim() != 3 || a.k.ndim() != 3 || a.v.ndim() != 3)
    return Support::No("expected vector bias, two matrices and three rank-three outputs");
  for (const auto *t : {&a.bias, &a.input, &a.other, &a.q, &a.k, &a.v}) {
    std::size_t count = 0;
    if (!unary_detail::element_count(*t, count) || !count)
      return Support::No("expected nonempty addressable tensors");
    for (auto stride : t->strides())
      if (stride < 0) return Support::No("negative QKV stride");
  }
  const auto n = a.other.size(1);
  if (a.input.size(1) != a.other.size(0) || a.bias.size(0) != n ||
      n % 3 || (n / 3) % a.q.size(2) || (n / 3) / a.q.size(2) != a.q.size(1) ||
      a.q.size(0) != a.input.size(0))
    return Support::No("expected T by K and K by 3HD projection");
  for (int i = 0; i < 3; ++i)
    if (a.k.size(i) != a.q.size(i) || a.v.size(i) != a.q.size(i))
      return Support::No("QKV output dimensions must match");
  if (a.input.dtype() != DataType::kBFloat16 || a.other.dtype() != a.input.dtype() ||
      a.bias.dtype() != a.input.dtype() || a.v.dtype() != a.input.dtype() ||
      a.q.dtype() != DataType::kFloat32 || a.k.dtype() != a.q.dtype())
    return Support::No("expected BF16 projection with widened float32 Q and K");
  auto valid = unary_detail::validate_inputs({&a.input, &a.bias, &a.other, &a.k, &a.v}, a.q, require_storage);
  if (!valid) return valid;
  valid = unary_detail::validate_inputs({&a.input, &a.bias, &a.other, &a.v}, a.k, require_storage);
  if (!valid) return valid;
  return unary_detail::validate_inputs({&a.input, &a.bias, &a.other}, a.v, require_storage);
}
} // namespace infini::ops::rules
