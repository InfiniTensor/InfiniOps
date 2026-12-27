#ifndef INFINI_OPS_BASE_RMS_NORM_PACK_INFINILM_H_
#define INFINI_OPS_BASE_RMS_NORM_PACK_INFINILM_H_
#include "common/contract.h"
#include "operator.h"

namespace infini::ops {
// DeepSeek V4 low-rank query. The input is a strided slice of the joined Q/KV
// projection. The BF16 normalized row feeds block-128 E4M3 conversion.
class RmsNormPackInfinilm : public Operator<RmsNormPackInfinilm> {
 public:
  RmsNormPackInfinilm(const Tensor input, const Tensor weight, float eps,
                      Tensor packed, Tensor scales) {
    if (input.ndim() != 2 || input.size(1) != 1024 || input.size(0) >= 64 ||
        input.stride(1) != 1 || input.stride(0) < 1024 ||
        input.dtype() != DataType::kBFloat16 ||
        weight.shape() != Tensor::Shape{1024} ||
        weight.dtype() != DataType::kBFloat16 ||
        packed.shape() != input.shape() || packed.dtype() != DataType::kUInt8 ||
        scales.shape() != Tensor::Shape{input.size(0), 8} ||
        scales.dtype() != DataType::kFloat32)
      INFINI_OPS_INVALID("Invalid low-rank query layout");
    for (const auto tensor : {weight, packed, scales})
      if (!tensor.IsContiguous() || tensor.device() != input.device())
        INFINI_OPS_INVALID("Invalid low-rank query storage");
  }
  virtual void operator()(const Tensor input, const Tensor weight, float eps,
                          Tensor packed, Tensor scales) const = 0;
};
}  // namespace infini::ops
#endif
