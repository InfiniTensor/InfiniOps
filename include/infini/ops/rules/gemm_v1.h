#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
namespace gemm_detail {
inline bool matrix_rank(const Tensor &tensor) {
  return tensor.ndim() == 2 || tensor.ndim() == 3;
}

inline bool matches_batch(const Tensor &tensor, std::size_t batch) {
  return tensor.ndim() == 2 || tensor.size(0) == batch ||
         (tensor.size(0) == 1 && tensor.stride(0) == 0);
}
} // namespace gemm_detail

template <unsigned Version, class Args, class Attrs>
Support gemm(const Context &, const Args &args, const Attrs &attrs,
             bool require_storage, bool) {
  static_assert(Version == 1, "unsupported GEMM rule version");
  const auto &a = args.a;
  const auto &b = args.b;
  const auto &y = args.y;
  if (!gemm_detail::matrix_rank(a) || !gemm_detail::matrix_rank(b) ||
      !gemm_detail::matrix_rank(y))
    return Support::No("GEMM requires rank-two or rank-three tensors");
  const int ta = attrs.trans_a.value_or(0);
  const int tb = attrs.trans_b.value_or(0);
  if ((ta != 0 && ta != 1) || (tb != 0 && tb != 1))
    return Support::No("GEMM transpose flags must be 0 or 1");
  const auto m = a.size(ta ? -1 : -2);
  const auto k = a.size(ta ? -2 : -1);
  const auto n = b.size(tb ? -2 : -1);
  const auto batch = y.ndim() == 3 ? y.size(0) : 1;
  if (!m || !n || !k || !batch || b.size(tb ? -1 : -2) != k ||
      y.size(-2) != m || y.size(-1) != n ||
      !gemm_detail::matches_batch(a, batch) || !gemm_detail::matches_batch(b, batch))
    return Support::No("GEMM matrix or batch dimensions do not match");
  if (attrs.full_fp32 && (a.dtype() != DataType::kFloat32 ||
                         b.dtype() != DataType::kFloat32 || y.dtype() != DataType::kFloat32))
    return Support::No("FullFp32 GEMM requires float32 operands and output");
  if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k) {
    const auto reduced = [](DataType t) {
      return t == DataType::kFloat16 || t == DataType::kBFloat16;
    };
    if (!reduced(a.dtype()) || !reduced(b.dtype()) || !reduced(y.dtype()))
      return Support::No("nondefault reduction or split-K policy requires FP16 or BF16 tensors");
  }
  auto valid = unary_detail::validate_storage(a, y, require_storage,
                                              unary_detail::Aliasing::Disjoint);
  if (!valid)
    return valid;
  return unary_detail::validate_storage(b, y, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
