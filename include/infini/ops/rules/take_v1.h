#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support take(const Context &, const Args &args, const Attrs &,
             bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Take rule version");
  const auto &input = args.input;
  const auto &index = args.index;
  const auto &out = args.out;
  if (index.dtype() != DataType::kInt64 || input.dtype() != out.dtype() ||
      index.shape() != out.shape())
    return Support::No("Take requires int64 indices and matching index/output shapes");
  std::size_t input_count = 0, output_count = 0;
  if (!unary_detail::element_count(input, input_count) ||
      !unary_detail::element_count(out, output_count) ||
      (output_count && !input_count))
    return Support::No("Take requires a representable nonempty indexed domain");
  return unary_detail::validate_inputs({&input, &index}, out, require_storage);
}
} // namespace infini::ops::rules
