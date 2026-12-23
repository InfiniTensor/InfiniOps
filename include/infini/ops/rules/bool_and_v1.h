#pragma once
#include <infini/ops/rules/binary_pointwise_v1.h>
namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support bool_and(const Context &ctx, const Args &args, const Attrs &attrs,
                bool require_storage, bool) {
  static_assert(Version == 1);
  if (args.input.dtype() != DataType::kBool || args.other.dtype() != DataType::kBool ||
      args.out.dtype() != DataType::kBool || args.input.shape() != args.other.shape() ||
      args.input.shape() != args.out.shape())
    return Support::No("BoolAnd requires same-shaped Bool tensors");
  return binary_pointwise<Version>(ctx, args, attrs, require_storage, false);
}
}
