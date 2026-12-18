#pragma once
#include <climits>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {
// Expand non-overlapping [slot, absolute start, length, packed offset, visible
// floor] runs in packed order. Unique live slots, then zero-length padding.
// The staged table is [one W-row history per run | packed current rows].
// Negative indices denote absence. Reuse this map across layers.
class RollingWindowMap : public Operator<RollingWindowMap> {
 public:
  RollingWindowMap(const Tensor runs, int64_t capacity, Tensor indices,
                   Tensor history, Tensor commits, Tensor slots,
                   Tensor positions) {
    if (runs.ndim() != 2 || runs.size(1) != 5 || indices.ndim() != 3 ||
        indices.size(1) != 1 || !indices.size(2) || capacity <= 0 ||
        capacity > INT_MAX || indices.size(2) > static_cast<size_t>(capacity) ||
        indices.size(0) > INT_MAX ||
        runs.size(0) > (INT_MAX - indices.size(0)) / indices.size(2) ||
        history.ndim() != 1 ||
        history.size(0) != runs.size(0) * indices.size(2) ||
        commits.ndim() != 1 || commits.size(0) != indices.size(0) ||
        slots.shape() != commits.shape() ||
        positions.shape() != commits.shape())
      throw std::invalid_argument(
          "RollingWindowMap expects [G,5], capacity >= W, [T,1,W], [G*W] and "
          "three [T] vectors");
    for (const auto& t : {runs, indices, history, commits, slots, positions})
      if (t.dtype() != DataType::kInt32 || !t.IsContiguous() ||
          t.device() != runs.device())
        throw std::invalid_argument(
            "RollingWindowMap requires contiguous int32 tensors on one device");
  }
  virtual void operator()(const Tensor runs, int64_t capacity, Tensor indices,
                          Tensor history, Tensor commits, Tensor slots,
                          Tensor positions) const = 0;
};
}  // namespace infini::ops
