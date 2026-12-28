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

inline void sorted_in_range(const at::Tensor &x, int64_t bound) {
  vector(x);
  TORCH_CHECK(bound > 0 && bound <= std::numeric_limits<int32_t>::max(), "invalid index bound");
  TORCH_CHECK(x.ge(0).all().item<bool>() && x.lt(bound).all().item<bool>(),
              "indices out of bounds");
  if (x.numel() > 1) {
    TORCH_CHECK(x.slice(0, 1).ge(x.slice(0, 0, x.numel() - 1)).all().item<bool>(),
                "indices must be nondecreasing");
  }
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
  sorted_in_range(offsets, values.numel() + 1);
  TORCH_CHECK(offsets.numel() >= 2 && offsets.select(0, 0).item<int64_t>() == 0 &&
              offsets.select(0, offsets.numel() - 1).item<int64_t>() == values.numel(),
              "invalid segment endpoints");
  TORCH_CHECK(values.ge(0).all().item<bool>() &&
              values.le(std::numeric_limits<int32_t>::max()).all().item<bool>(),
              "invalid index payload");
}
} // namespace infini::ops::aten_ops::indices
