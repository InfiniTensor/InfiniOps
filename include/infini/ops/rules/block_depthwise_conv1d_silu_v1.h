#pragma once
#include <infini/ops/rules/multi_view_v1.h>
#include <infini/ops/rules/block_metadata_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support block_depthwise_conv1d_silu(const Context &, const Args &a, const Attrs &t,
                 bool storage, bool) {
  static_assert(Version == 1);
  auto ok = multi_view_detail::validate(
      {&a.input, &a.state, &a.indices, &a.weight, &a.valid, &a.right_weight},
      {&a.out}, storage);
  if (!ok) return ok;
  if (a.input.ndim() != 2 || a.out.shape() != a.input.shape() ||
      !block_metadata_detail::block(a.indices, a.valid, t.block_size, a.input.size(0)))
    return Support::No("invalid convolution rows or block metadata");
  const auto channels = a.input.size(1);
  if (a.state.ndim() != 3 || a.state.size(1) != channels || a.weight.ndim() != 3 ||
      a.weight.size(0) != channels || a.weight.size(1) != 1 || !a.weight.size(2) ||
      a.state.size(2) != a.weight.size(2) - 1 ||
      a.right_weight.ndim() != 3 || a.right_weight.size(0) != channels ||
      a.right_weight.size(1) != 1 || !a.right_weight.size(2) ||
      !block_metadata_detail::reduced(a.input.dtype()))
    return Support::No("expected per-channel taps and left width minus one history rows");
  for (const auto *x : {&a.state, &a.out, &a.weight, &a.right_weight})
    if (x->dtype() != a.input.dtype())
      return Support::No("convolution dtype mismatch");
  return Support::Yes();
}
} // namespace infini::ops::rules
