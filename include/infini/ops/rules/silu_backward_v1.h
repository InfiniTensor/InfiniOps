#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support silu_backward(const Context &context, const Args &args, const Attrs &, bool storage, bool) {
  static_assert(Version == 1);
  const auto dtype = args.input.dtype();
  if ((dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
      args.grad_output.dtype() != dtype || args.grad_input.dtype() != dtype ||
      args.grad_output.shape() != args.input.shape() || args.grad_input.shape() != args.input.shape())
    return Support::No("SiluBackward requires equal shapes and floating dtypes");
  if (args.input.device() != context.device || args.grad_output.device() != context.device ||
      args.grad_input.device() != context.device)
    return Support::No("SiluBackward requires all tensors on the context device");
  auto support = unary_detail::validate_storage(args.input, args.grad_input, storage,
                                                unary_detail::Aliasing::Disjoint);
  if (!support) return support;
  return unary_detail::validate_storage(args.grad_output, args.grad_input, storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
