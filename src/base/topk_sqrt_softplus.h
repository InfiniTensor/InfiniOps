#pragma once
#include <climits>
#include <cmath>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
// Add the correction bias for expert selection only. The FP32 scores used
// for weighting are unbiased. The caller supplies temperature-scaled logits.
class TopkSqrtSoftplus : public Operator<TopkSqrtSoftplus> {
 public:
  TopkSqrtSoftplus(const Tensor logits, const Tensor bias, bool normalize,
                   float multiplier, Tensor weights, Tensor ids) {
    if (logits.ndim() != 2 || logits.size(0) > INT_MAX ||
        logits.size(1) > INT_MAX || logits.dtype() != DataType::kFloat32 ||
        bias.ndim() != 1 || bias.size(0) != logits.size(1) ||
        bias.dtype() != DataType::kFloat32 || weights.ndim() != 2 ||
        weights.size(0) != logits.size(0) || !weights.size(1) ||
        weights.size(1) > logits.size(1) ||
        weights.dtype() != DataType::kFloat32 ||
        ids.shape() != weights.shape() || ids.dtype() != DataType::kInt32 ||
        !std::isfinite(multiplier))
      throw std::invalid_argument(
          "TopkSqrtSoftplus expects FP32 [T,E] and [E], FP32/I32 [T,K]");
    for (const auto& t : {logits, bias, weights, ids})
      if (!t.IsContiguous() || t.device() != logits.device())
        throw std::invalid_argument(
            "TopkSqrtSoftplus requires contiguous tensors on one device");
  }
  virtual void operator()(const Tensor logits, const Tensor bias,
                          bool normalize, float multiplier, Tensor weights,
                          Tensor ids) const = 0;
};
}  // namespace infini::ops
