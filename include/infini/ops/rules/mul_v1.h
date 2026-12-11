#pragma once
#include <infini/ops/rules/binary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support mul(const Context &ctx, const Args &args, const Attrs &attrs, bool require_storage,
            bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported tensor Mul rule version");
  return binary_pointwise<1>(ctx, args, attrs, require_storage, permits_exact_input_alias);
}
} // namespace infini::ops::rules
