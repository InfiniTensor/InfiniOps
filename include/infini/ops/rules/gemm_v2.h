#pragma once
#include <infini/ops/rules/gemm_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support gemm_v2(const Context &context, const Args &args, const Attrs &attrs,
                bool require_storage, bool extra) {
  static_assert(Version == 1, "unsupported GEMM V2 rule version");
  auto result = gemm<1>(context, args, attrs, require_storage, extra);
  if (!result) return result;
  if ((attrs.allow_reduced_precision_reduction || !attrs.allow_split_k) &&
      ((args.a.dtype() != DataType::kFloat16 && args.a.dtype() != DataType::kBFloat16) ||
       (args.b.dtype() != DataType::kFloat16 && args.b.dtype() != DataType::kBFloat16) ||
       (args.y.dtype() != DataType::kFloat16 && args.y.dtype() != DataType::kBFloat16)))
    return Support::No("nondefault reduction or split-K policy requires FP16 or BF16 tensors");
  return Support::Yes();
}
}
