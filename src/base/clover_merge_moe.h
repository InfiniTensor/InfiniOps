#pragma once

#include <cassert>
#include <cstdint>

#include "operator.h"

namespace infini::ops {

// Clover-specific interface of the expert-budget decoder, used through the
// C++ API. A live row takes its fresh routed output, any other row the output
// cached by the preceding call. `out` receives the selection and `cache` is
// updated with it. `out` may be `fresh` or `cache`; `fresh` and `cache` must be
// disjoint, and no two of the three may overlap partly.
class CloverMergeMoe : public Operator<CloverMergeMoe> {
 public:
  CloverMergeMoe(const Tensor fresh, const Tensor live, Tensor cache,
                 Tensor out) {
    assert(fresh.ndim() == 2 && live.numel() == fresh.size(0) &&
           cache.shape() == fresh.shape() && out.shape() == fresh.shape() &&
           cache.dtype() == fresh.dtype() && out.dtype() == fresh.dtype() &&
           live.dtype() == DataType::kInt8 && fresh.IsContiguous() &&
           cache.IsContiguous() && out.IsContiguous() && live.IsContiguous() &&
           fresh.device() == live.device() &&
           fresh.device() == cache.device() && fresh.device() == out.device() &&
           "CloverMergeMoe: invalid cached rows.");
    assert(Disjoint(fresh, cache) &&
           "CloverMergeMoe: `fresh` and `cache` must be disjoint.");
    assert(DisjointOrSame(fresh, out) && DisjointOrSame(cache, out) &&
           "CloverMergeMoe: `out` must equal `fresh` or `cache`, or be "
           "disjoint from both.");
  }

  virtual void operator()(const Tensor fresh, const Tensor live, Tensor cache,
                          Tensor out) const = 0;

 private:
  // The three tensors are contiguous and of one shape, so their byte spans
  // are equal: two of them are either the same storage or disjoint. The
  // distance form cannot overflow.
  static bool Disjoint(const Tensor a, const Tensor b) {
    const auto left = reinterpret_cast<std::uintptr_t>(a.data());
    const auto right = reinterpret_cast<std::uintptr_t>(b.data());
    const auto bytes = a.numel() * a.element_size();
    return left <= right ? right - left >= bytes : left - right >= bytes;
  }

  static bool DisjointOrSame(const Tensor a, const Tensor b) {
    return a.data() == b.data() || Disjoint(a, b);
  }
};

}  // namespace infini::ops
