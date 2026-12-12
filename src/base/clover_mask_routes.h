#pragma once

#include <cassert>
#include <cstdint>

#include "operator.h"

namespace infini::ops {

// Clover-specific interface of the expert-budget decoder, used through the
// C++ API. Every expert ID of `ids` (`[rows, topk]`) on a row that is not live
// is replaced by the out-of-range sentinel `num_experts`, which must be the
// expert count of the routed MoE so that its alignment drops the route. `out`
// may be `ids`, but must not overlap it partly. The IDs are 32- or 64-bit
// integers, as the providers dispatch them.
class CloverMaskRoutes : public Operator<CloverMaskRoutes> {
 public:
  CloverMaskRoutes(const Tensor ids, const Tensor live, int64_t num_experts,
                   Tensor out) {
    assert(ids.ndim() == 2 && ids.IsContiguous() && live.IsContiguous() &&
           out.IsContiguous() && live.numel() == ids.size(0) &&
           out.shape() == ids.shape() &&
           (ids.dtype() == DataType::kInt32 ||
            ids.dtype() == DataType::kInt64) &&
           out.dtype() == ids.dtype() && live.dtype() == DataType::kInt8 &&
           ids.device() == live.device() && ids.device() == out.device() &&
           "CloverMaskRoutes: invalid routes.");
    assert(DisjointOrSame(ids, out) &&
           "CloverMaskRoutes: `out` must be `ids` or disjoint from it.");
  }

  virtual void operator()(const Tensor ids, const Tensor live,
                          int64_t num_experts, Tensor out) const = 0;

 private:
  // Both tensors are contiguous and of one shape, so their byte spans are
  // equal: they are either the same storage or disjoint. The distance form
  // cannot overflow.
  static bool DisjointOrSame(const Tensor a, const Tensor b) {
    const auto left = reinterpret_cast<std::uintptr_t>(a.data());
    const auto right = reinterpret_cast<std::uintptr_t>(b.data());
    const auto bytes = a.numel() * a.element_size();
    return left == right || (left <= right ? right - left >= bytes
                                           : left - right >= bytes);
  }
};

}  // namespace infini::ops
