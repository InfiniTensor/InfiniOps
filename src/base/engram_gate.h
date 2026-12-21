#pragma once
#include <climits>
#include <cmath>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
// For each copy of the residual, combine its key with the shared value.
// weight = q_weight * k_weight in FP32. Output may alias streams.
class EngramGate : public Operator<EngramGate> {
 public:
  EngramGate(const Tensor streams, const Tensor kv, const Tensor weight,
             float eps, Tensor out) {
    if (streams.ndim() != 3 || !streams.size(1) || !streams.size(2) ||
        streams.dtype() != DataType::kBFloat16 || kv.ndim() != 2 ||
        kv.size(0) != streams.size(0) ||
        kv.size(1) != (streams.size(1) + 1) * streams.size(2) ||
        kv.dtype() != streams.dtype() || weight.ndim() != 2 ||
        weight.size(0) != streams.size(1) ||
        weight.size(1) != streams.size(2) ||
        weight.dtype() != DataType::kFloat32 ||
        out.shape() != streams.shape() || out.dtype() != streams.dtype() ||
        !(eps > 0) || !std::isfinite(eps))
      throw std::invalid_argument(
          "EngramGate: invalid shape, dtype or epsilon");
    for (const auto& t : {streams, kv, weight, out})
      if (!t.IsContiguous() || t.device() != streams.device())
        throw std::invalid_argument("EngramGate: invalid layout/device");
  }
  virtual void operator()(const Tensor streams, const Tensor kv,
                          const Tensor weight, float eps, Tensor out) const = 0;
};
}  // namespace infini::ops
