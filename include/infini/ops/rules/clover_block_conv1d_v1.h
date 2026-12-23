#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <infini/ops/rules/clover_block_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support clover_block_conv1d(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.input, &a.state, &a.indices, &a.weight, &a.valid, &a.right_weight},
      {&a.out}, storage);
  if (!ok) return ok;
  if (a.input.ndim() != 2 || a.out.shape() != a.input.shape() ||
      !clover_detail::block(a.indices, a.valid, t.block_size, a.input.size(0)))
    return Support::No("invalid convolution rows or block metadata");
  const auto channels = a.input.size(1);
  if (a.state.ndim() != 3 || a.state.size(1) != channels || a.state.size(2) != 3 ||
      a.weight.shape() != Tensor::Shape{channels, 1, 4} ||
      a.right_weight.shape() != Tensor::Shape{channels, 1, 3} ||
      !clover_detail::reduced(a.input.dtype()))
    return Support::No("expected three history rows and four left, three right taps");
  for (const auto *x : {&a.state, &a.out, &a.weight, &a.right_weight})
    if (x->dtype() != a.input.dtype())
      return Support::No("convolution dtype mismatch");
  return Support::Yes();
}
} // namespace infini::ops::rules
