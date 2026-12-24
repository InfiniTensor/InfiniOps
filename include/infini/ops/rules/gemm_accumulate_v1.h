#pragma once
#include <infini/ops/rules/gemm_v1.h>

#include <cmath>
#include <optional>

namespace infini::ops::rules {

template <unsigned Version, class Args, class Attrs>
Support gemm_accumulate(const Context &context, const Args &args,
                        const Attrs &attrs, bool require_storage, bool) {
  static_assert(Version == 1, "unsupported accumulated GEMM rule version");
  if (!std::isfinite(attrs.alpha) || !std::isfinite(attrs.beta))
    return Support::No("GEMM accumulation coefficients must be finite");
  struct MatrixOptions {
    std::optional<int> trans_a, trans_b;
    bool full_fp32 = true;
    bool allow_reduced_precision_reduction = false;
    bool allow_split_k = true;
  };
  return gemm<1>(context, args, MatrixOptions{int(attrs.trans_a), int(attrs.trans_b)},
                 require_storage, false);
}

} // namespace infini::ops::rules
