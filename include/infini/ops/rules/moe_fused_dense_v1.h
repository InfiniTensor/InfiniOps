#pragma once
#include <infini/ops/rules/moe_align_block_size_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support moe_fused_dense(const Context &, const Args &args, const Attrs &attrs,
                        bool require_storage, bool) {
  static_assert(Version == 1, "unsupported fused MoE dense rule version");
  if (args.hidden.ndim() != 2 || args.w13.ndim() != 3 || args.w2.ndim() != 3 ||
      args.ids.ndim() != 2 || args.sorted.ndim() != 1 || args.experts.ndim() != 1 ||
      args.total.shape() != Tensor::Shape{1} || attrs.block_size <= 0)
    return Support::No("fused MoE dense ranks or block size are invalid");
  const auto n = args.hidden.size(0), h = args.hidden.size(1), e = args.w13.size(0),
             m = args.w2.size(2), k = args.ids.size(1);
  if (!n || !h || !e || !m || !k || m > std::numeric_limits<std::size_t>::max() / 2 ||
      args.output.shape() != args.hidden.shape() || args.w13.shape() != Tensor::Shape{e, 2 * m, h} ||
      args.w2.shape() != Tensor::Shape{e, h, m} || args.ids.size(0) != n ||
      args.weights.shape() != args.ids.shape())
    return Support::No("fused MoE dense matrix and route dimensions do not match");
  const auto dtype = args.hidden.dtype();
  if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
      args.output.dtype() != dtype || args.w13.dtype() != dtype || args.w2.dtype() != dtype ||
      args.weights.dtype() != DataType::kFloat32 || args.ids.dtype() != DataType::kInt32 ||
      args.sorted.dtype() != DataType::kInt32 || args.experts.dtype() != DataType::kInt32 ||
      args.total.dtype() != DataType::kInt32 ||
      (args.bias1 && (args.bias1->shape() != Tensor::Shape{e, 2 * m} || args.bias1->dtype() != dtype)) ||
      (args.bias2 && (args.bias2->shape() != Tensor::Shape{e, h} || args.bias2->dtype() != dtype)))
    return Support::No("fused MoE dense requires homogeneous reduced floats and FP32/I32 routing");
  std::size_t pairs = 0, capacity = 0, blocks = 0;
  if (!unary_detail::element_count(args.ids, pairs) ||
      !moe_align_detail::capacity(pairs, e, static_cast<std::size_t>(attrs.block_size), capacity, blocks) ||
      args.sorted.size(0) < capacity || args.experts.size(0) < blocks)
    return Support::No("fused MoE dense alignment capacity is insufficient");
  const Tensor *reads[] = {&args.hidden, &args.w13, &args.w2, &args.weights, &args.ids,
      &args.sorted, &args.experts, &args.total, args.bias1 ? &*args.bias1 : nullptr,
      args.bias2 ? &*args.bias2 : nullptr};
  for (const auto *input : reads) {
    if (!input) continue;
    std::size_t elements = 0;
    if (!unary_detail::element_count(*input, elements))
      return Support::No("fused MoE dense element count overflows");
    auto support = unary_detail::validate_storage(*input, args.output, require_storage,
        input == &args.hidden ? unary_detail::Aliasing::ExactInput : unary_detail::Aliasing::Disjoint);
    if (!support) return support;
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
