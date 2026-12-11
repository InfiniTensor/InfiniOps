#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <infini/ops/rules/quant_i8_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support i8_gemm(const Context &, const Args &args, const Attrs &,
                bool require_storage, bool) {
  static_assert(Version == 1, "unsupported I8 GEMM rule version");
  if (args.c.ndim() != 2 || args.a.ndim() != 2 || args.b.ndim() != 2 ||
      args.a.dtype() != DataType::kInt8 || args.b.dtype() != DataType::kInt8 ||
      !quant_i8_detail::floating(args.c.dtype()) ||
      args.a_scale.dtype() != DataType::kFloat32 || args.b_scale.dtype() != DataType::kFloat32)
    return Support::No("I8 GEMM requires rank-two I8 operands, floating output and FP32 scales");
  const auto m = args.c.size(0), n = args.c.size(1), k = args.a.size(1);
  if (!m || !n || !k || args.a.size(0) != m || args.b.shape() != Tensor::Shape{k, n} ||
      args.a_scale.shape() != Tensor::Shape{m, 1} || args.b_scale.shape() != Tensor::Shape{n, 1} ||
      (args.bias && (args.bias->shape() != args.c.shape() || args.bias->dtype() != args.c.dtype())))
    return Support::No("I8 GEMM matrix, scales or bias dimensions do not match");
  std::size_t count = 0;
  for (const auto *tensor : {&args.c, &args.a, &args.b})
    if (!unary_detail::element_count(*tensor, count))
      return Support::No("I8 GEMM tensor element count is out of range");
  const auto disjoint = unary_detail::Aliasing::Disjoint;
  for (const auto *tensor : {&args.a, &args.a_scale, &args.b, &args.b_scale}) {
    auto support = unary_detail::validate_storage(*tensor, args.c, require_storage, disjoint);
    if (!support)
      return support;
  }
  if (args.bias)
    return unary_detail::validate_storage(*args.bias, args.c, require_storage, disjoint);
  return Support::Yes();
}
} // namespace infini::ops::rules
