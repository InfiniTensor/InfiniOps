#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>

#include <limits>

namespace infini::ops::rules {
namespace random_fill_detail {
inline double finite_limit(DataType dtype) {
  switch (dtype) {
  case DataType::kFloat16: return 65504.0;
  case DataType::kBFloat16: return 0x1.fep127;
  case DataType::kFloat32: return std::numeric_limits<float>::max();
  default: return 0;
  }
}

template<class Args>
Support validate(const Args &args, bool require_storage) {
  if (!finite_limit(args.out.dtype()) || !args.out.IsContiguous() || args.offset < 0)
    return Support::No("random fill requires contiguous floating output and a nonnegative offset");
  return unary_detail::validate_storage(args.out, args.out, require_storage,
                                         unary_detail::Aliasing::ExactInput);
}
} // namespace random_fill_detail

template<unsigned Version, class Args, class Attrs>
Support uniform(const Context &, const Args &args, const Attrs &attrs,
                bool require_storage, bool) {
  static_assert(Version == 1);
  const auto max = random_fill_detail::finite_limit(args.out.dtype());
  if (!(attrs.from >= -max && attrs.from <= attrs.to && attrs.to <= max &&
        attrs.to - attrs.from <= max))
    return Support::No("uniform bounds or span exceed the output dtype");
  return random_fill_detail::validate(args, require_storage);
}

template<unsigned Version, class Args, class Attrs>
Support bernoulli_scalar(const Context &, const Args &args, const Attrs &attrs,
                         bool require_storage, bool) {
  static_assert(Version == 1);
  if (!(attrs.probability >= 0 && attrs.probability <= 1))
    return Support::No("Bernoulli probability must be in [0,1]");
  return random_fill_detail::validate(args, require_storage);
}
} // namespace infini::ops::rules
