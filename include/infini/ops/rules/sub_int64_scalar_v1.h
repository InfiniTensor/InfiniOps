#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support sub_int64_scalar(const Context &ctx, const Args &args, const Attrs &attrs,
                         bool require_storage, bool) {
  static_assert(Version == 1);
  if (args.input.dtype() != DataType::kInt64 || args.out.dtype() != DataType::kInt64)
    return Support::No("SubInt64Scalar requires INT64 input and output");
  return unary_pointwise<Version>(ctx, args, attrs, require_storage, false);
}
}
