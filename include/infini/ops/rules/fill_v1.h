#pragma once
#include <infini/ops/rules/scalar_value_v1.h>
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {

template <unsigned Version, class Args, class Attrs>
Support fill(const Context &, const Args &args, const Attrs &attrs,
             bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Fill rule version");
  const auto &out = args.out;
  if (!scalar_detail::scalar_in_domain(out, attrs.value))
    return Support::No("Fill scalar is outside the output dtype domain");
  std::size_t elements = 0;
  if (!unary_detail::element_count(out, elements))
    return Support::No("Fill element count overflows");
  // The shared storage checker treats this as an exact alias of one view.
  return unary_detail::validate_storage(out, out, require_storage,
                                        unary_detail::Aliasing::ExactInput);
}

template <unsigned Version, class Args, class Attrs>
Support fill_from_tensor(const Context &, const Args &args, const Attrs &,
                         bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Fill device scalar rule version");
  const auto &value = args.value;
  const auto &out = args.out;
  std::size_t elements = 0;
  if (value.dtype() != out.dtype() ||
      !unary_detail::element_count(value, elements) || elements != 1)
    return Support::No("Fill requires one scalar with the output dtype");
  if (!unary_detail::element_count(out, elements))
    return Support::No("Fill element count overflows");
  return unary_detail::validate_storage(value, out, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
