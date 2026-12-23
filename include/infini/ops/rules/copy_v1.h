#pragma once
#include <infini/ops/detail/rule_traits.h>
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
struct CopyRuleTraits : ::infini::ops::detail::RuleTraits {
  static constexpr bool accepts(::infini::ops::detail::Aliasing policy) {
    return policy != ::infini::ops::detail::Aliasing::SnapshotInput;
  }
};
template <unsigned Version>
constexpr CopyRuleTraits copy(::infini::ops::detail::RuleQuery) {
  static_assert(Version == 1);
  return {};
}
template <unsigned Version, class Args, class Attrs>
Support copy(const Context &, const Args &args, const Attrs &,
             bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported Copy rule version");
  const auto &input = args.input;
  const auto &out = args.out;
  if (input.dtype() != out.dtype() || input.ndim() > out.ndim())
    return Support::No("Copy requires matching dtypes and a broadcastable rank");
  const auto padding = out.ndim() - input.ndim();
  for (std::size_t i = 0; i < input.ndim(); ++i)
    if (input.size(i) != 1 && input.size(i) != out.size(i + padding))
      return Support::No("Copy input cannot broadcast to the output shape");
  std::size_t count = 0;
  if (!unary_detail::element_count(out, count))
    return Support::No("Copy output element count exceeds indexing range");
  return unary_detail::validate_storage(input, out, require_storage,
      permits_exact_input_alias ? unary_detail::Aliasing::ExactInput
                                : unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
