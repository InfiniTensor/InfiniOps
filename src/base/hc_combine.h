#pragma once
#include <climits>
#include <optional>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
// Collapse S residual streams with the pre coefficients (no branch), or
// expand a sublayer result using its post coefficients and residual matrix.
class HcCombine : public Operator<HcCombine> {
 public:
  HcCombine(const Tensor residual, const Tensor mixes,
            std::optional<Tensor> branch, Tensor out) {
    if (residual.ndim() != 3 || residual.dtype() != DataType::kBFloat16 ||
        !residual.size(1) || residual.size(1) > INT_MAX || !residual.size(2) ||
        residual.size(2) > INT_MAX / residual.size(1) || mixes.ndim() != 2 ||
        mixes.size(0) != residual.size(0) ||
        mixes.size(1) != residual.size(1) * (residual.size(1) + 2) ||
        mixes.dtype() != DataType::kFloat32)
      throw std::invalid_argument(
          "invalid HcCombine stream or coefficient shape");
    auto dense = branch ? *branch : out;
    if (dense.ndim() != 2 || dense.size(0) != residual.size(0) ||
        dense.size(1) != residual.size(2) ||
        (branch && out.shape() != residual.shape()) ||
        dense.dtype() != residual.dtype() || out.dtype() != residual.dtype())
      throw std::invalid_argument(
          "HcCombine expects BF16 [T,S,D] streams, [T,D] sublayer");
    for (const auto& t : {dense, out, residual, mixes})
      if (!t.IsContiguous() || t.device() != residual.device())
        throw std::invalid_argument(
            "HcCombine requires contiguous storage on one device");
  }
  virtual void operator()(const Tensor residual, const Tensor mixes,
                          std::optional<Tensor> branch, Tensor out) const = 0;
};
}  // namespace infini::ops
