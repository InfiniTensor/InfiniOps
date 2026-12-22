#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support floating_predicate(const Context &, const Args &args, const Attrs &,
                             bool require_storage, bool) {
  static_assert(Version == 1);
  if (args.input.dtype() != DataType::kFloat32 || args.out.dtype() != DataType::kBool ||
      args.input.shape() != args.out.shape())
    return Support::No("Floating predicate requires equal shapes, FP32 input and Bool output");
  return unary_detail::validate_storage(args.input, args.out, require_storage,
                                         unary_detail::Aliasing::Disjoint);
}
}
