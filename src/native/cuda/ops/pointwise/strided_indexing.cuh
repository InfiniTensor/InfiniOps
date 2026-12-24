#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include "tensor.h"

namespace infini::ops::pointwise_indexing {

constexpr std::size_t kMaxRank = 32;

struct Layout {
  std::size_t rank{};
  std::size_t shape[kMaxRank]{};
  std::size_t input_strides[kMaxRank]{};
  std::size_t output_strides[kMaxRank]{};

  __device__ void Offsets(std::size_t index, std::size_t& input_offset,
                          std::size_t& output_offset) const {
    input_offset = 0;
    output_offset = 0;
    for (std::size_t dim = rank; dim != 0;) {
      --dim;
      const auto coordinate = index % shape[dim];
      index /= shape[dim];
      input_offset += coordinate * input_strides[dim];
      output_offset += coordinate * output_strides[dim];
    }
  }
};

inline Layout MakeLayout(const Tensor& input, const Tensor& out) {
  Layout layout{};
  layout.rank = input.ndim();
  for (std::size_t dim = 0; dim < layout.rank; ++dim) {
    layout.shape[dim] = input.size(dim);
    layout.input_strides[dim] = static_cast<std::size_t>(input.strides()[dim]);
    layout.output_strides[dim] = static_cast<std::size_t>(out.strides()[dim]);
  }
  return layout;
}

inline bool ByteSpan(const Tensor& tensor, bool contiguous,
                     std::size_t& bytes) {
  const auto element_size = tensor.element_size();
  const auto max_elements =
      std::numeric_limits<std::size_t>::max() / element_size;
  std::size_t elements = tensor.numel();
  if (!contiguous) {
    elements = 1;
    for (std::size_t dim = 0; dim < tensor.ndim(); ++dim) {
      const auto stride = tensor.strides()[dim];
      if (stride < 0) return false;
      const auto steps = tensor.size(dim) - 1;
      const auto offset = static_cast<std::size_t>(stride);
      if (steps && offset > (max_elements - elements) / steps) return false;
      elements += steps * offset;
    }
  }
  if (elements > max_elements) return false;
  bytes = elements * element_size;
  return true;
}

inline bool NonOverlappingOutput(const Tensor& out) {
  std::array<std::pair<std::size_t, std::size_t>, kMaxRank> dimensions{};
  std::size_t count = 0;
  for (std::size_t dim = 0; dim < out.ndim(); ++dim) {
    if (out.size(dim) > 1) {
      dimensions[count++] = {static_cast<std::size_t>(out.strides()[dim]),
                             out.size(dim)};
    }
  }
  std::sort(dimensions.begin(), dimensions.begin() + count);
  std::size_t span = 1;
  for (std::size_t dim = 0; dim < count; ++dim) {
    const auto [stride, extent] = dimensions[dim];
    if (stride < span) return false;
    span += (extent - 1) * stride;
  }
  return true;
}

// The caller checks shape, dtype and device before validating layout.
inline bool Supports(const Tensor& input, const Tensor& out) {
  if (!out.numel()) return true;
  const auto src = reinterpret_cast<std::uintptr_t>(input.data());
  const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
  if (!src || !dst) return false;

  const bool input_contiguous = input.IsContiguous();
  const bool out_contiguous = out.IsContiguous();
  const bool contiguous = input_contiguous && out_contiguous;
  if (!contiguous && out.ndim() > kMaxRank) return false;

  std::size_t input_bytes = 0;
  std::size_t output_bytes = 0;
  if (!ByteSpan(input, input_contiguous, input_bytes) ||
      !ByteSpan(out, out_contiguous, output_bytes) ||
      (!out_contiguous && !NonOverlappingOutput(out))) {
    return false;
  }
  if (src == dst) {
    return input.dtype() == out.dtype() &&
           (contiguous || input.strides() == out.strides());
  }
  return src < dst ? dst - src >= input_bytes : src - dst >= output_bytes;
}

}  // namespace infini::ops::pointwise_indexing
