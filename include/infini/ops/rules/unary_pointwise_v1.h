#pragma once
#include <infini/ops/detail/output_layout.h>
#include <initializer_list>
#include <infini/ops/runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace infini::ops::rules {
namespace unary_detail {
enum class Aliasing { Disjoint, ExactInput, SnapshotInput };
inline constexpr auto max_span =
    static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());

inline bool element_count(const Tensor &tensor, std::size_t &count) {
  const auto shape = tensor.shape();
  if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
    count = 0;
    return true;
  }
  count = 1;
  for (auto extent : shape) {
    if (extent > max_span / count)
      return false;
    count *= extent;
  }
  return true;
}

inline bool extend_span(std::size_t &span, std::size_t extent,
                        std::size_t stride) {
  if (stride && extent > (max_span - span) / stride)
    return false;
  span += extent * stride;
  return true;
}

inline bool byte_span(const Tensor &tensor, std::size_t &bytes) {
  std::size_t span = 1;
  for (std::size_t i = 0; i < tensor.ndim(); ++i)
    if (!extend_span(span, tensor.size(i) - 1, tensor.stride(i)))
      return false;
  if (span > max_span / tensor.element_size())
    return false;
  bytes = span * tensor.element_size();
  return true;
}

inline bool nonoverlapping(const Tensor &out) {
  std::vector<std::pair<std::size_t, std::size_t>> axes;
  for (std::size_t i = 0; i < out.ndim(); ++i)
    if (out.size(i) > 1)
      axes.emplace_back(out.stride(i), out.size(i));
  std::sort(axes.begin(), axes.end());
  std::size_t span = 1;
  for (const auto &[stride, size] : axes)
    if (stride < span || !extend_span(span, size - 1, stride))
      return false;
  return true;
}
inline Support validate_storage(const Tensor &input, const Tensor &out,
                                bool require_storage, Aliasing aliasing,
                                bool allow_interleaved = false) {
  if (!detail::has_matching_strides(input) || !detail::has_matching_strides(out))
    return Support::No("shape/stride cardinality mismatch");
  bool empty = false;
  for (std::size_t i = 0; i < input.ndim(); ++i)
    if (input.stride(i) < 0)
      return Support::No("unary strides must be nonnegative");
  for (std::size_t i = 0; i < out.ndim(); ++i) {
    if (out.stride(i) < 0)
      return Support::No("unary strides must be nonnegative");
    empty = empty || out.size(i) == 0;
  }
  if (empty)
    return Support::Yes();
  std::size_t input_bytes = 0, out_bytes = 0;
  if (!unary_detail::byte_span(input, input_bytes) ||
      !unary_detail::byte_span(out, out_bytes) ||
      (!unary_detail::nonoverlapping(out) &&
       !(allow_interleaved && detail::classify_output_layout(out) == detail::OutputLayout::Disjoint)))
    return Support::No("unary layout is overlapping or exceeds the addressable span");
  if (!input.data() || !out.data())
    return require_storage ? Support::No("unary execution requires storage")
                           : Support::Yes();
  const auto src = reinterpret_cast<std::uintptr_t>(input.data());
  const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
  if (src % input.element_size() || dst % out.element_size())
    return Support::No("unary storage is not naturally aligned");
  const auto max_address = std::numeric_limits<std::uintptr_t>::max();
  if (src > max_address - input_bytes || dst > max_address - out_bytes)
    return Support::No("unary storage range overflows");
  const bool exact_input = src == dst && input.dtype() == out.dtype() &&
                           input.shape() == out.shape() && input.strides() == out.strides();
  if (src < dst + out_bytes && dst < src + input_bytes &&
      aliasing != Aliasing::SnapshotInput &&
      !(aliasing == Aliasing::ExactInput && exact_input))
    return Support::No("unary input and output storage overlap");
  return Support::Yes();
}
// Validate each read against the destination in declaration order. Reads
// may alias each other. Callers with mixed alias permissions check separately.
inline Support validate_inputs(std::initializer_list<const Tensor *> inputs,
                               const Tensor &out, bool require_storage,
                               Aliasing aliasing = Aliasing::Disjoint,
                               bool allow_interleaved = false) {
  for (const auto *input : inputs) {
    if (!input)
      return Support::No("missing required input");
    auto support = validate_storage(*input, out, require_storage, aliasing, allow_interleaved);
    if (!support)
      return support;
  }
  return Support::Yes();
}
} // namespace unary_detail

template <unsigned Version, class Args, class Attrs>
Support unary_pointwise(const Context &, const Args &args, const Attrs &,
                        bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported unary rule version");
  const auto &input = args.input;
  const auto &out = args.out;
  if (input.shape() != out.shape() || input.dtype() != out.dtype())
    return Support::No("unary input/output shape or dtype mismatch");
  return unary_detail::validate_storage(input, out, require_storage,
      permits_exact_input_alias ? unary_detail::Aliasing::ExactInput
                                : unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
