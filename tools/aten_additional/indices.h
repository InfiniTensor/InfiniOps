#pragma once
#include <ATen/core/Tensor.h>
#include <limits>

namespace infini::ops::aten_ops::indices {
// These are data-dependent execution checks, not storage metadata checks.
// Use the selected stream for all reductions. Only predicate scalars return
// to the host. A failed check must precede any index-based device write.
inline void vector(const at::Tensor &x) {
  TORCH_CHECK(x.dim() == 1 && x.scalar_type() == at::kLong && x.numel() > 0 &&
              x.numel() < std::numeric_limits<int32_t>::max(), "invalid index vector");
}

inline at::Tensor nondecreasing(const at::Tensor &x) {
  return x.slice(0, 1).ge(x.slice(0, 0, x.numel() - 1)).all();
}

inline void sorted_in_range(const at::Tensor &x, int64_t bound) {
  vector(x);
  TORCH_CHECK(bound > 0 && bound <= std::numeric_limits<int32_t>::max(), "invalid index bound");
  // For sorted rows the endpoints bound every element. Compare adjacent
  // values directly, since subtracting malformed int64 indices can overflow.
  auto valid = x.select(0, 0).ge(0).logical_and(x.select(0, -1).lt(bound));
  if (x.numel() > 1) valid = valid.logical_and(nondecreasing(x));
  TORCH_CHECK(valid.item<bool>(), "expected nondecreasing indices in range");
}

inline void along_axis(const at::Tensor &input, int64_t dim, const at::Tensor &index) {
  const auto rank = input.dim();
  TORCH_CHECK(rank > 0 && dim >= -rank && dim < rank, "invalid axis");
  TORCH_CHECK(index.dim() == rank && index.scalar_type() == at::kLong && index.numel() > 0,
              "expected nonempty int64 indices of matching rank");
  if (dim < 0) dim += rank;
  for (int64_t i = 0; i < rank; ++i) {
    TORCH_CHECK(i == dim || index.size(i) <= input.size(i), "indices exceed an unselected axis");
  }
  TORCH_CHECK(index.ge(0).logical_and(index.lt(input.size(dim))).all().item<bool>(),
              "indices out of bounds");
}

inline void segments(const at::Tensor &offsets, const at::Tensor &values) {
  vector(values);
  vector(offsets);
  TORCH_CHECK(offsets.numel() >= 2, "expected at least two segment endpoints");
  // Ordered, exact endpoints also imply that all offsets are in range.
  auto endpoints = offsets.select(0, 0).eq(0).logical_and(offsets.select(0, -1).eq(values.numel()));
  // Reduce separately so only one full-length payload mask is live at once.
  auto payload = values.ge(0).all();
  payload = payload.logical_and(values.le(std::numeric_limits<int32_t>::max()).all());
  auto valid = endpoints.logical_and(nondecreasing(offsets)).logical_and(payload);
  TORCH_CHECK(valid.item<bool>(), "invalid segment offsets or index payload");
}
} // namespace infini::ops::aten_ops::indices
