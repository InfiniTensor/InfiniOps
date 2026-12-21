#pragma once
#include <climits>
#include <cmath>
#include <optional>
#include <stdexcept>

#include "operator.h"

namespace infini::ops {
// x is block-rounded BF16. Each local expert stores gate/up/down in row-major
// order (down is [H,I], the other two [I,H]), one UE8M0 byte per 32 weights.
// An optional BF16 shared expert uses the same matrix order. Sum in FP32.
class Mxfp4Moe : public Operator<Mxfp4Moe> {
 public:
  Mxfp4Moe(const Tensor x, const Tensor ids, const Tensor weights,
           const Tensor packed, const Tensor scales,
           std::optional<Tensor> shared, int64_t first, float limit,
           Tensor scratch, Tensor out) {
    if (x.ndim() != 2 || x.dtype() != DataType::kBFloat16 || !x.size(1) ||
        x.size(1) % 32 || x.size(1) > INT_MAX || ids.ndim() != 2 ||
        ids.size(0) != x.size(0) || !ids.size(1) || ids.size(1) >= INT_MAX ||
        ids.dtype() != DataType::kInt32 || weights.shape() != ids.shape() ||
        weights.dtype() != DataType::kFloat32 || out.shape() != x.shape() ||
        out.dtype() != DataType::kFloat32 || scratch.ndim() != 3 ||
        scratch.dtype() != x.dtype() || scratch.size(0) != x.size(0) ||
        scratch.size(1) != ids.size(1) + bool(shared) || !scratch.size(2) ||
        scratch.size(2) % 32 || scratch.size(2) > INT_MAX ||
        !std::isfinite(limit) || limit <= 0)
      throw std::invalid_argument(
          "Mxfp4Moe: invalid input, routing or scratch tensor");
    const auto n = x.size(1) * scratch.size(2);
    if (packed.ndim() != 3 || !packed.size(0) || packed.size(0) > INT_MAX ||
        first < 0 || first > INT_MAX - int64_t(packed.size(0)) ||
        packed.size(1) != 3 || packed.size(2) != n / 2 ||
        packed.dtype() != DataType::kUInt8 || scales.ndim() != 3 ||
        scales.size(0) != packed.size(0) || scales.size(1) != 3 ||
        scales.size(2) != n / 32 || scales.dtype() != DataType::kUInt8 ||
        (shared && (shared->ndim() != 2 || shared->size(0) != 3 ||
                    shared->size(1) != n || shared->dtype() != x.dtype())))
      throw std::invalid_argument(
          "Mxfp4Moe: invalid expert partition or weights");
    for (const auto& t :
         {x, ids, weights, packed, scales, shared.value_or(x), scratch, out})
      if (!t.IsContiguous() || t.device() != x.device())
        throw std::invalid_argument(
            "Mxfp4Moe expects contiguous tensors on one device");
  }
  virtual void operator()(const Tensor x, const Tensor ids,
                          const Tensor weights, const Tensor packed,
                          const Tensor scales, std::optional<Tensor> shared,
                          int64_t first, float limit, Tensor scratch,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
