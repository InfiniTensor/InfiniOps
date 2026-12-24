#pragma once

#include <stdexcept>
#include <optional>
#include <vector>
#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, ops/triton/qwen4_exp/qsa_rmsnorm_mrope.py
class TritonQsaRmsnormMrope : public Operator<TritonQsaRmsnormMrope> {
 public:
  TritonQsaRmsnormMrope(const Tensor tensor, const Tensor weight,
                  const Tensor cos_sin, const double eps,
                  const std::vector<int64_t> mrope_section, const int64_t rope_dim,
                  const std::optional<Tensor> positions, Tensor out) {
    if (tensor.ndim() != 3 || tensor.size(2) != 128 || tensor.stride(2) != 1 ||
        weight.shape() != Tensor::Shape{128} || !weight.IsContiguous() ||
        tensor.dtype() != DataType::kBFloat16 || tensor.dtype() != weight.dtype() ||
        tensor.dtype() != out.dtype() || out.shape() != tensor.shape() ||
        !out.IsContiguous() || eps <= 0 || rope_dim <= 0 || rope_dim > 128 || rope_dim % 2 ||
        (cos_sin.ndim() != 2 && cos_sin.ndim() != 3) || cos_sin.stride(-1) != 1 ||
        cos_sin.size(-1) != static_cast<size_t>(rope_dim) ||
        (cos_sin.dtype() != DataType::kBFloat16 && cos_sin.dtype() != DataType::kFloat32) ||
        tensor.device() != cos_sin.device() || tensor.device() != out.device() ||
        tensor.device() != weight.device())
      throw std::invalid_argument("invalid QSA RMSNorm MRoPE input");
    if (positions) {
      if (cos_sin.ndim() != 2 || !cos_sin.size(0) ||
          (positions->ndim() != 1 && positions->ndim() != 2) ||
          positions->size(-1) != tensor.size(0) || positions->device() != tensor.device() ||
          (positions->dtype() != DataType::kInt32 && positions->dtype() != DataType::kInt64))
        throw std::invalid_argument("invalid QSA rotary positions");
    } else if (cos_sin.size(-2) != tensor.size(0)) {
      throw std::invalid_argument("inconsistent QSA rotary rows");
    }
    if ((positions ? positions->ndim() == 2 : cos_sin.ndim() == 3) &&
        ((positions ? positions->size(0) : cos_sin.size(0)) != 3 || mrope_section.size() != 3))
      throw std::invalid_argument("QSA MRoPE needs three axes");
  }

  virtual void operator()(const Tensor tensor, const Tensor weight,
                  const Tensor cos_sin, const double eps,
                  const std::vector<int64_t> mrope_section, const int64_t rope_dim,
                  const std::optional<Tensor> positions, Tensor out) const = 0;
};

}  // namespace infini::ops
