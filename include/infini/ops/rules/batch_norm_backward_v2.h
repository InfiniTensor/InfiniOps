#pragma once
#include <infini/ops/rules/batch_norm_training_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support batch_norm_backward_with_epsilon(const Context &ctx, const Args &args, const Attrs &attrs,
                                         bool require_storage, bool flag) {
  static_assert(Version == 1, "unsupported BatchNormBackwardV2 rule version");
  if (!attrs.epsilon.has_value() || !std::isfinite(*attrs.epsilon) || *attrs.epsilon < 0)
    return Support::No("BatchNormBackwardV2 requires a finite nonnegative epsilon");
  return batch_norm_backward<1>(ctx, args, attrs, require_storage, flag);
}
}
