#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
#include <numeric>

namespace infini::ops::rules {
// Prove disjointness for interleaved row slices (e.g. Q and gate) even when
// their bounding spans intersect. Each row occupies a contiguous byte interval.
inline bool disjoint_row_slices(const Tensor &a, const Tensor &b) {
  if (!a.ndim() || !b.ndim() || a.stride(-1) != 1 || b.stride(-1) != 1) return false;
  std::size_t period = 0;
  for (auto t : {&a, &b})
    for (std::size_t i = 0; i + 1 < t->ndim(); ++i)
      if (t->size(i) > 1)
        period = std::gcd(period, static_cast<std::size_t>(t->stride(i)) * t->element_size());
  if (!period) return false;
  auto x = reinterpret_cast<std::uintptr_t>(a.data()) % period;
  auto y = reinterpret_cast<std::uintptr_t>(b.data()) % period;
  const auto delta = y >= x ? y - x : period - (x - y);
  return delta >= a.size(-1) * a.element_size() && period - delta >= b.size(-1) * b.element_size();
}

// List a mutable state tensor once, among writes. Null entries are absent
// optional tensors. Read-only operands may share storage with one another.
template<std::size_t R, std::size_t W>
inline Support tensor_layout(const Tensor *const (&reads)[R],
                               const Tensor *const (&writes)[W], bool storage) {
  // Validate each view once, including the injectivity of writable views.
  // Only the disjointness test depends on a pair. Keep the validated spans
  // on this call's stack: binding addresses may change between submissions.
  struct Range {
    const Tensor *tensor;
    std::uintptr_t first, end;
  };
  Range ranges[R + W];
  std::size_t count = 0, num_reads = 0;
  for (std::size_t i = 0; i < R + W; ++i) {
    const Tensor *t = i < R ? reads[i] : writes[i - R];
    if (!t) continue;
    auto status = stateful_detail::view(*t, i >= R, storage);
    if (!status) return status;
    if (!t->data() || !t->numel()) continue;
    std::size_t bytes;
    if (!unary_detail::byte_span(*t, bytes))
      return Support::No("tensor span overflow");
    const auto first = reinterpret_cast<std::uintptr_t>(t->data());
    if (i < R) ++num_reads;
    ranges[count++] = {t, first, first + bytes};
  }
  for (std::size_t i = num_reads; i < count; ++i) {
    const auto &out = ranges[i];
    for (std::size_t j = 0; j < i; ++j) {
      const auto &other = ranges[j];
      if (other.first < out.end && out.first < other.end &&
          !disjoint_row_slices(*other.tensor, *out.tensor))
        return Support::No("tensor storage overlap");
    }
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
