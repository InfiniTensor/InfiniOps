#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support relu(const Context &, const Args &args, const Attrs &, bool require_storage,
             bool) {
  static_assert(Version == 1, "unsupported ReLU rule version");
  if (args.input.shape() != args.out.shape() || args.input.dtype() != args.out.dtype())
    return Support::No("ReLU requires matching input and output shape and dtype");
  return unary_detail::validate_storage(args.input, args.out, require_storage,
                                        unary_detail::Aliasing::SnapshotInput);
}
} // namespace infini::ops::rules
