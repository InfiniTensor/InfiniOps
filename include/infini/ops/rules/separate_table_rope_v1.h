#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <infini/ops/rules/scalar_value_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support separate_table_rope(const Context &, const Args &args, const Attrs &,
                           bool require_storage, bool) {
  static_assert(Version == 1, "unsupported separate-table RoPE rule version");
  const auto &input = args.input;
  const auto &out = args.out;
  const auto &positions = args.positions;
  const auto &sine = args.sin_table;
  const auto &cosine = args.cos_table;
  const auto rank = input.ndim();
  if ((rank != 3 && rank != 4) || input.shape() != out.shape() ||
      input.dtype() != out.dtype() || !scalar_detail::floating_storage(input.dtype()) ||
      !scalar_detail::floating_storage(sine.dtype()) || sine.dtype() != cosine.dtype() ||
      scalar_detail::floating_storage(positions.dtype()))
    return Support::No("separate-table RoPE requires matching floating views and integer positions");
  const auto width = input.size(-1);
  if (!width || width % 2 || sine.ndim() != 2 ||
      sine.shape() != cosine.shape() || sine.size(1) != width / 2)
    return Support::No("separate-table RoPE requires half-width sine and cosine tables");
  const auto sequence = input.size(rank - 3);
  const auto batch = rank == 4 ? input.size(0) : 1;
  if (!((positions.ndim() == 1 && positions.size(0) == sequence) ||
        (positions.ndim() == 2 && positions.size(0) == batch && positions.size(1) == sequence)))
    return Support::No("separate-table RoPE positions must match sequence or batch/sequence");
  std::size_t count = 0;
  if (!unary_detail::element_count(out, count) || (count && !sine.size(0)))
    return Support::No("separate-table RoPE element count or position table is invalid");
  for (const auto *tensor : {&input, &positions, &sine, &cosine}) {
    auto support = unary_detail::validate_storage(*tensor, out, require_storage,
                                                  unary_detail::Aliasing::Disjoint);
    if (!support)
      return support;
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
