#pragma once
#include <infini/ops/rules/quant_i8_v1.h>
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <cmath>

namespace infini::ops::rules {
namespace moe_topk_detail {
template <class Args>
Support validate(const Args &args, bool require_storage) {
  if (args.input.ndim() != 2 || !quant_i8_detail::floating(args.input.dtype()) ||
      args.weights.ndim() != 2 || args.weights.dtype() != DataType::kFloat32 ||
      args.weights.size(0) != args.input.size(0) || !args.input.size(1) ||
      !args.weights.size(1) || args.weights.size(1) > args.input.size(1) ||
      args.indices.shape() != args.weights.shape() ||
      (args.indices.dtype() != DataType::kInt32 && args.indices.dtype() != DataType::kUInt32 &&
       args.indices.dtype() != DataType::kInt64) ||
      args.token_indices.shape() != args.weights.shape() ||
      args.token_indices.dtype() != DataType::kInt32)
    return Support::No("MoE routing requires floating logits, FP32 weights and matching integer outputs");
  if (args.bias && (args.bias->shape() != Tensor::Shape{args.input.size(1)} ||
                    args.bias->dtype() != DataType::kFloat32))
    return Support::No("MoE routing bias must be an FP32 expert vector");
  if (args.padding && (args.padding->shape() != Tensor::Shape{args.input.size(0)} ||
                       args.padding->dtype() != DataType::kBool))
    return Support::No("MoE routing padding must be a boolean token vector");
  const Tensor *outputs[] = {&args.weights, &args.indices, &args.token_indices};
  for (std::size_t i = 0; i < 3; ++i) {
    std::size_t elements = 0;
    if (!unary_detail::element_count(*outputs[i], elements))
      return Support::No("MoE routing output count overflows");
    for (const auto *input : {&args.input, args.bias ? &*args.bias : nullptr,
                              args.padding ? &*args.padding : nullptr}) {
      if (!input) continue;
      auto support = unary_detail::validate_storage(*input, *outputs[i], require_storage,
                                                   unary_detail::Aliasing::Disjoint);
      if (!support) return support;
    }
    for (std::size_t j = 0; j < i; ++j) {
      auto support = unary_detail::validate_storage(*outputs[j], *outputs[i], require_storage,
                                                   unary_detail::Aliasing::Disjoint);
      if (!support) return support;
    }
  }
  return Support::Yes();
}
} // namespace moe_topk_detail

template <unsigned Version, class Args, class Attrs>
Support topk_softmax(const Context &, const Args &args, const Attrs &attrs,
                     bool require_storage, bool) {
  static_assert(Version == 1, "unsupported MoE routing rule version");
  if (!std::isfinite(attrs.softcap) || attrs.softcap < 0 ||
      !std::isfinite(attrs.min_sum) || attrs.min_sum < 0)
    return Support::No("MoE softcap and minimum sum must be finite and nonnegative");
  return moe_topk_detail::validate(args, require_storage);
}

template <unsigned Version, class Args, class Attrs>
Support topk_sigmoid(const Context &, const Args &args, const Attrs &attrs,
                     bool require_storage, bool) {
  static_assert(Version == 1, "unsupported MoE routing rule version");
  if (!std::isfinite(attrs.routed_scaling_factor))
    return Support::No("MoE routed scaling factor must be finite");
  return moe_topk_detail::validate(args, require_storage);
}
} // namespace infini::ops::rules
