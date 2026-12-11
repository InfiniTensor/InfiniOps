#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <infini/ops/rules/scalar_value_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support mrope(const Context &, const Args &args, const Attrs &attrs,
              bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported multi-axis rotary rule version");
  const auto sections = static_cast<std::int64_t>(attrs.sections_t) +
                        attrs.sections_h + attrs.sections_w;
  if (attrs.head_size <= 0 || attrs.rotary_dim < 0 || attrs.rotary_dim > attrs.head_size ||
      attrs.rotary_dim % 2 || attrs.sections_t < 0 || attrs.sections_h < 0 ||
      attrs.sections_w < 0 || sections != attrs.rotary_dim / 2)
    return Support::No("MRoPE head, rotary dimension or axis sections are invalid");
  if (args.q.ndim() != 2 || args.k.ndim() != 2 ||
      args.q.shape() != args.qo.shape() || args.k.shape() != args.ko.shape() ||
      args.k.size(0) != args.q.size(0) ||
      !scalar_detail::floating_storage(args.q.dtype()))
    return Support::No("MRoPE requires matching rank-two floating input/output pairs");
  for (const auto *tensor : {&args.q, &args.k, &args.qo, &args.ko})
    if (tensor->dtype() != args.q.dtype() || tensor->size(1) % attrs.head_size)
      return Support::No("MRoPE hidden dimensions must contain whole matching-dtype heads");
  if (args.cos.ndim() != 2 || args.cos.shape() != args.sin.shape() ||
      args.cos.size(1) != static_cast<std::size_t>(attrs.rotary_dim / 2) ||
      args.cos.dtype() != args.q.dtype() || args.sin.dtype() != args.q.dtype() ||
      (args.p.dtype() != DataType::kInt32 && args.p.dtype() != DataType::kInt64) ||
      !((args.p.ndim() == 1 && args.p.size(0) == args.q.size(0)) ||
        (args.p.ndim() == 2 && args.p.size(0) == 3 && args.p.size(1) == args.q.size(0))) ||
      (args.q.size(0) && attrs.rotary_dim && !args.cos.size(0)))
    return Support::No("MRoPE angle tables or position axes are invalid");
  std::size_t count = 0;
  if (!unary_detail::element_count(args.q, count) ||
      !unary_detail::element_count(args.k, count))
    return Support::No("MRoPE element count is outside the addressable domain");
  const auto aliasing = permits_exact_input_alias ? unary_detail::Aliasing::ExactInput
                                                  : unary_detail::Aliasing::Disjoint;
  auto support = unary_detail::validate_storage(args.q, args.qo, require_storage, aliasing);
  if (!support)
    return support;
  support = unary_detail::validate_storage(args.k, args.ko, require_storage, aliasing);
  if (!support)
    return support;
  const auto disjoint = unary_detail::Aliasing::Disjoint;
  for (const auto *input : {&args.q, &args.qo}) {
    support = unary_detail::validate_storage(*input, args.ko, require_storage, disjoint);
    if (!support)
      return support;
  }
  support = unary_detail::validate_storage(args.k, args.qo, require_storage, disjoint);
  if (!support || !attrs.rotary_dim)
    return support;
  for (const auto *read : {&args.cos, &args.sin, &args.p})
    for (const auto *out : {&args.qo, &args.ko}) {
      support = unary_detail::validate_storage(*read, *out, require_storage, disjoint);
      if (!support)
        return support;
    }
  return Support::Yes();
}
} // namespace infini::ops::rules
