#pragma once
#include <climits>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
// Snapshot history into the first H rows of staged, then scatter the
// remaining T rows into the ring. Writers to live rows must be unique.
// Project the current rows directly into the staged suffix before calling.
class RingExchange : public Operator<RingExchange> {
 public:
  RingExchange(const Tensor history, const Tensor commits, Tensor ring,
               Tensor staged) {
    if (history.ndim() != 1 || commits.ndim() != 1 ||
        history.dtype() != DataType::kInt32 ||
        commits.dtype() != DataType::kInt32 || ring.ndim() != 3 ||
        staged.ndim() != 3 || ring.size(1) != 1 || staged.size(1) != 1 ||
        !ring.size(2) || ring.size(2) > INT_MAX ||
        staged.size(2) != ring.size(2) || ring.size(0) > INT_MAX ||
        history.size(0) > INT_MAX || commits.size(0) > INT_MAX ||
        staged.size(0) != history.size(0) + commits.size(0) ||
        ring.dtype() != DataType::kBFloat16 || staged.dtype() != ring.dtype())
      throw std::invalid_argument(
          "RingExchange expects I32 [H], [T], BF16 [C,1,D], [H+T,1,D]");
    for (const auto& t : {history, commits, ring, staged})
      if (!t.IsContiguous() || t.device() != ring.device())
        throw std::invalid_argument(
            "RingExchange requires contiguous tensors on one device");
  }
  virtual void operator()(const Tensor history, const Tensor commits,
                          Tensor ring, Tensor staged) const = 0;
};
}  // namespace infini::ops
