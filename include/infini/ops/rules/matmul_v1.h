#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {

template <unsigned Version, class Args, class Attrs>
Support matmul(const Context &, const Args &args, const Attrs &attrs,
               bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Matmul rule version");
  const auto &input = args.input;
  const auto &other = args.other;
  const auto &out = args.out;
  if (!input.ndim() || !other.ndim())
    return Support::No("Matmul operands must have rank at least one");

  const auto input_shape = input.shape();
  const auto other_shape = other.shape();
  if (std::find(input_shape.begin(), input_shape.end(), 0) != input_shape.end() ||
      std::find(other_shape.begin(), other_shape.end(), 0) != other_shape.end())
    return Support::No("Matmul V1 requires positive extents");
  if (input.dtype() != other.dtype() || input.dtype() != out.dtype())
    return Support::No("Matmul requires matching operand and output dtypes");
  if (attrs.full_fp32 && input.dtype() != DataType::kFloat32)
    return Support::No("FullFp32 Matmul requires float32 storage");

  const bool has_rows = input.ndim() >= 2;
  const bool has_columns = other.ndim() >= 2;
  if (input.size(-1) != other.size(has_columns ? -2 : -1))
    return Support::No("Matmul reduction extents do not match");

  const auto input_batch = has_rows ? input.ndim() - 2 : 0;
  const auto other_batch = has_columns ? other.ndim() - 2 : 0;
  const auto batch = std::max(input_batch, other_batch);
  if (out.ndim() != batch + has_rows + has_columns ||
      (has_rows && out.size(batch) != input.size(-2)) ||
      (has_columns && out.size(-1) != other.size(-1)))
    return Support::No("Matmul output rank or matrix extents do not match");

  for (std::size_t from_right = 1; from_right <= batch; ++from_right) {
    const auto left = from_right <= input_batch ? input.size(input_batch - from_right) : 1;
    const auto right = from_right <= other_batch ? other.size(other_batch - from_right) : 1;
    if ((left != right && left != 1 && right != 1) ||
        out.size(batch - from_right) != std::max(left, right))
      return Support::No("Matmul batch extents do not broadcast to the output");
  }

  for (const auto *tensor : {&input, &other, &out}) {
    std::size_t logical_elements = 0;
    if (!unary_detail::element_count(*tensor, logical_elements))
      return Support::No("Matmul logical element count exceeds the addressable range");
  }

  const auto aliasing = unary_detail::Aliasing::Disjoint;
  auto valid = unary_detail::validate_storage(input, out, require_storage, aliasing);
  if (!valid)
    return valid;
  return unary_detail::validate_storage(other, out, require_storage, aliasing);
}

} // namespace infini::ops::rules
