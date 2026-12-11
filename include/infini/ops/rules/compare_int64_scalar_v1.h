#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support compare_int64_scalar(const Context &, const Args &args, const Attrs &,
                             bool require_storage, bool) {
  static_assert(Version == 1);
  if (args.input.dtype() != DataType::kInt64 || args.out.dtype() != DataType::kBool ||
      args.input.shape() != args.out.shape())
    return Support::No("CompareInt64Scalar requires equal shapes, INT64 input and Bool output");
  return unary_detail::validate_storage(args.input, args.out, require_storage,
                                         unary_detail::Aliasing::Disjoint);
}
}
