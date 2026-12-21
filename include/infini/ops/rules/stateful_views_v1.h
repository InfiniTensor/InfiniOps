#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules::stateful_detail {
// Read views may broadcast. Writable views must be injective. Validate each
// view independently, including zero-work calls whose parameter/state buffers
// remain nonempty, before checking pairwise write/read storage relationships.
inline Support view(const Tensor &tensor, bool writable, bool require_storage) {
  if (!detail::has_matching_strides(tensor))
    return Support::No("shape/stride cardinality mismatch");
  for (std::size_t axis = 0; axis < tensor.ndim(); ++axis)
    if (tensor.stride(axis) < 0)
      return Support::No("stateful tensor strides must be nonnegative");
  std::size_t elements = 0, bytes = 0;
  if (!unary_detail::element_count(tensor, elements))
    return Support::No("stateful tensor element count exceeds the addressable range");
  // byte_span assumes nonempty dimensions; avoid unsigned extent-1 for zero.
  if (!elements) return Support::Yes();
  if (!unary_detail::byte_span(tensor, bytes) ||
      (writable && !unary_detail::nonoverlapping(tensor)))
    return Support::No("stateful tensor layout overlaps or exceeds the addressable range");
  if (!tensor.data())
    return require_storage ? Support::No("stateful execution requires storage") : Support::Yes();
  const auto address = reinterpret_cast<std::uintptr_t>(tensor.data());
  if (address % tensor.element_size() || address > std::numeric_limits<std::uintptr_t>::max() - bytes)
    return Support::No("stateful tensor storage is misaligned or overflows");
  return Support::Yes();
}
inline Support relationship(const Tensor &read, const Tensor &write, bool require_storage,
                             bool exact_alias = false) {
  if (!read.numel() || !write.numel()) return Support::Yes();
  return unary_detail::validate_storage(read, write, require_storage,
      exact_alias ? unary_detail::Aliasing::ExactInput : unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules::stateful_detail
