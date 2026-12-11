#pragma once
#include <infini/ops/rules/binary_pointwise_v1.h>
namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support threshold_backward(const Context &ctx, const Args &args, const Attrs &attrs,
                           bool storage, bool) {
  static_assert(Version == 1, "unsupported threshold backward rule");
  if (args.input.shape() != args.other.shape() || args.input.shape() != args.out.shape())
    return Support::No("threshold backward requires identical tensor shapes");
  return binary_pointwise<1>(ctx, args, attrs, storage, false);
}
}
