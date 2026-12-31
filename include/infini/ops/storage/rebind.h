#pragma once

#include <infini/rt/tensor.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infini::ops::storage {
namespace detail {

// ATen tensor-source offsets are signed element deltas from the source
// origin. RT offsets are bytes from the beginning of this Storage region.
inline std::size_t byte_offset(const rt::Tensor &source, std::int64_t delta) {
  const auto origin = source.byte_offset();
  const auto width = source.element_size();
  if (delta < 0) {
    const auto n = static_cast<std::uint64_t>(-(delta + 1)) + 1;
    if (n > origin / width)
      throw std::out_of_range("view precedes storage region");
    return origin - static_cast<std::size_t>(n) * width;
  }
  const auto available = source.storage().capacity() - origin;
  if (static_cast<std::uint64_t>(delta) > available / width)
    throw std::out_of_range("view starts beyond storage region");
  return origin + static_cast<std::size_t>(delta) * width;
}

inline rt::Layout layout(rt::DataType dtype,
                         const std::vector<std::int64_t> &sizes,
                         const std::vector<std::int64_t> &strides) {
  using Stride = std::ptrdiff_t;
  constexpr auto limit = std::numeric_limits<Stride>::max();
  if (!strides.empty() && strides.size() != sizes.size())
    throw std::invalid_argument("stride rank mismatch");
  rt::Layout result{{}, dtype, {}};
  result.shape.reserve(sizes.size());
  result.strides.reserve(sizes.size());
  for (auto n : sizes) {
    if (n < 0 || n > limit)
      throw std::invalid_argument("invalid dimension");
    result.shape.push_back(static_cast<std::size_t>(n));
  }
  for (auto s : strides) {
    if (s < 0 || s > limit)
      throw std::invalid_argument("invalid element stride");
    result.strides.push_back(static_cast<Stride>(s));
  }
  if (strides.empty()) {
    // Omitted ATen strides treat empty axes as size one. In particular,
    // [2, 0, 3] has strides [3, 3, 1], not [0, 3, 1].
    result.strides.resize(sizes.size());
    Stride step = 1;
    for (auto i = sizes.size(); i-- > 0;) {
      result.strides[i] = step;
      if (i && sizes[i]) {
        if (sizes[i] > limit / step)
          throw std::length_error("contiguous stride overflow");
        step *= static_cast<Stride>(sizes[i]);
      }
    }
  }
  return result;
}

inline void compatible(const rt::Tensor &target, const rt::Tensor &source) {
  target.require(rt::Access::ReadOnly);
  source.require(rt::Access::ReadOnly);
  if (target.device() != source.device() || target.dtype() != source.dtype())
    throw std::invalid_argument("rebind requires the same device and dtype");
}

} // namespace detail

// Only RT owns and validates the backing allocation. No copy, kernel, stream
// handoff, or growth of shared storage takes place. Overlapping views are
// retained for reads but cannot be projected into writable operator arguments.
inline rt::Tensor view(const rt::Tensor &source, std::int64_t element_delta,
                       const std::vector<std::int64_t> &sizes,
                       const std::vector<std::int64_t> &strides = {}) {
  source.require(rt::Access::ReadOnly);
  const auto offset = detail::byte_offset(source, element_delta);
  auto layout = detail::layout(source.dtype(), sizes, strides);
  auto access = source.access();
  if (access == rt::Access::ReadWrite && !strides.empty() &&
      rt::inspect_layout(layout).internal_overlap != rt::Overlap::No)
    access = rt::Access::ReadOnly;
  return rt::Tensor::bind(source.storage(), offset, std::move(layout), access);
}

// Replace one owning handle. Complete all checks before releasing its old
// reference, even for a self-rebind. Borrowed descriptors must be reacquired.
inline rt::Tensor &rebind(rt::Tensor &target, const rt::Tensor &source) {
  detail::compatible(target, source);
  if (&target != &source)
    target = source;
  return target;
}

inline rt::Tensor &rebind(rt::Tensor &target, const rt::Tensor &source,
                          std::int64_t element_delta,
                          const std::vector<std::int64_t> &sizes,
                          const std::vector<std::int64_t> &strides = {}) {
  detail::compatible(target, source);
  if (!source.is_contiguous())
    throw std::invalid_argument("offset rebind requires a contiguous source");
  return target = view(source, element_delta, sizes, strides);
}

} // namespace infini::ops::storage
